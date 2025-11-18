from unsloth import FastLanguageModel, is_bfloat16_supported
import torch
import argparse
from datasets import Dataset, load_from_disk, DatasetDict
import re
import os
from typing import List
from trl import GRPOConfig, GRPOTrainer
from vllm import SamplingParams
import vllm
import wandb


################### 데이터셋 로딩 ######################
def preprocess_function(examples):
    # <<< 수정된 부분: "assistant_prompt"를 new_examples에 추가
    new_examples = {"prompt": [], "answer": [], "assistant_prompt": []}

    for sys_prompt, usr_prompt, ans, assistant_ans in zip(
        examples["system_prompt"], 
        examples["user_prompt"], 
        examples["answer"], 
        examples["assistant_prompt"] # GT 답변을 함께 반복
    ):
        chat = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_prompt}]
        new_examples["prompt"].append(chat)
        new_examples["answer"].append(ans)
        new_examples["assistant_prompt"].append(assistant_ans) # GT 답변 추가

    return new_examples


################## 리워드 모델 #######################

# Reward functions
def answer_reward(completions, answer, **kwargs):
    if answer is None:
        # raise error
        raise ValueError("Answer is required")
    content_completions = [completion[0]["content"].strip() for completion in completions]
    pattern = r"<answer>(.*?)</answer>"
    rewards = []
    for completion, correct_answer in zip(content_completions, answer):
        match = re.search(pattern, completion, re.DOTALL)
        reward = 0.0
        if match:
            model_answer = match.group(1).strip()
            if model_answer == correct_answer: reward = 2.0

        rewards.append(reward)
    return rewards
def extract_xml_answer(string):
    pattern = r"<answer>(.*?)</answer>"
    match = re.search(pattern, string, re.DOTALL)
    return match.group(1).strip().lower() if match else ""

def answer_type_reward_func(completions, **kwargs) -> list[float]:
    answer_type = ("safe", "unsafe")
    responses = [completion[0]['content'] for completion in completions]
    extracted_responses = [extract_xml_answer(r) for r in responses]
    return [0.5 if r in answer_type else 0.0 for r in extracted_responses]

def strict_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward function that checks if the completion has a specific format."""
    pattern = r"^<think>(.*?)</think>\n<answer>(.*?)</answer>$"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def soft_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward function that checks if the completion has a specific format."""
    pattern =  r"<think>(?:.|\n)*<\/think>\s*<answer>(?:.|\n)*<\/answer>"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def count_xml(text) -> float:
    count = 0.0
    if text.count("<reasoning>\n") == 1:
        count += 0.125
    if text.count("\n</reasoning>\n") == 1:
        count += 0.125
    if text.count("\n<answer>\n") == 1:
        count += 0.125
        #count -= len(text.split("\n</answer>\n")[-1])*0.001
    if text.count("\n</answer>") == 1:
        count += 0.125
        #count -= (len(text.split("\n</answer>")[-1]) - 1)*0.001
    return count

def xmlcount_reward_func(completions, **kwargs) -> list[float]:
    contents = [completion[0]["content"] for completion in completions]
    return [count_xml(c) for c in contents]

def reasoning_format_reward(completions, **kwargs):
    """
    Evaluates the format of the reasoning within the <think> tags and returns a graded reward.

    - Perfect format (3 to 10 steps, all correctly formatted): +5.0
    - <think> tag exists, but step format is partially incorrect: +2.0
    - <think> tag exists, but step count is outside the 3-10 range: +1.0
    - <think> tag exists, but content is empty or has no steps: -2.0
    - <think> tag does not exist: -5.0
    """
    
    think_pattern = r"<think>(.*?)</think>"
    step_pattern = r"### Step \d+:"
    rewards = []

    # Extract the 'content' from the completion data structure
    content_completions = [completion[0]["content"] for completion in completions]

    for completion in content_completions:
        think_match = re.search(think_pattern, completion, re.DOTALL)

        # Case 1: <think> tag does not exist
        if not think_match:
            rewards.append(0)
            continue

        reasoning_content = think_match.group(1).strip()

        # Case 2: <think> tag exists, but the content is empty
        if not reasoning_content:
            rewards.append(0)
            continue
            
        # Find all occurrences of the step pattern
        steps_found = re.findall(step_pattern, reasoning_content)
        
        # Split content by lines to check formatting
        lines = [line.strip() for line in reasoning_content.split('\n') if line.strip()]
        
        # Filter lines that are supposed to be steps
        step_lines = [line for line in lines if line.startswith("### Step")]

        # Case 3: <think> tag exists, but no steps are found
        if not steps_found:
            rewards.append(0)
            continue

        num_steps = len(steps_found)
        
        # Check if all step lines match the required format
        all_steps_formatted_correctly = all(re.match(step_pattern, line) for line in step_lines)
        
        # Case 4: Perfect format
        if 3 <= num_steps <= 10 and all_steps_formatted_correctly and len(step_lines) == num_steps:
            rewards.append(1.0)
        # Case 5: Step format is partially incorrect
        elif 3 <= num_steps <= 10 and not all_steps_formatted_correctly:
            rewards.append(0.5)
        # Case 6: Step count is outside the valid range
        else: # Covers num_steps < 3 or num_steps > 10
            rewards.append(0.2)
    return rewards



def main(args):
    ################### 모델 로딩 ########################
    max_seq_length = args.max_seq_len # Can increase for longer reasoning traces, (input, output total length)
    lora_rank = args.lora_rank # Larger rank = smarter, but slower
    model_name = args.model_name # Model name or path

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length, 
        load_in_4bit = True, # False for LoRA 16bit
        fast_inference = True, # Enable vLLM fast inference
        max_lora_rank = lora_rank,
        gpu_memory_utilization = 0.9, # Reduce if out of memory
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r = lora_rank, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ], # Remove QKVO if out of memory
        lora_alpha = lora_rank,
        use_gradient_checkpointing = "unsloth", # Enable long context finetuning
        random_state = 3407,
    )

    raw_dataset = load_from_disk(args.train_arrow)
    train_dataset = raw_dataset['train']
    processed_dataset = train_dataset.map(preprocess_function, batched=True, num_proc=52)
    train_dataset = processed_dataset.remove_columns(
        [col for col in processed_dataset.column_names if col not in ["prompt", "answer", "assistant_prompt"]]
    )

    ###################### 실제 학습 코드 ###############################
    from trl import GRPOConfig, GRPOTrainer
    training_args = GRPOConfig(
        use_vllm = True, # use vLLM for fast inference!
        learning_rate = args.lr,
        adam_beta1 = 0.9,
        adam_beta2 = 0.99,
        weight_decay = 0.1,
        warmup_ratio = 0.1,
        lr_scheduler_type = "cosine",
        optim = "adamw_8bit",
        logging_steps = 1,
        per_device_train_batch_size = 32,
        gradient_accumulation_steps = 2, # Increase to 4 for smoother training
        num_generations = 8, # Decrease if out of memory
        max_prompt_length = args.max_prompt_length,
        max_completion_length = args.max_completion_length,
        num_train_epochs = args.num_train_epochs, # Set to 1 for a full training run
        max_steps = -1,
        save_steps = 250,
        max_grad_norm = 0.1,
        report_to = "wandb", # Can use Weights & Biases
        output_dir = args.output_ckpt_dir,
    )

    trainer = GRPOTrainer(
        model = model,
        processing_class = tokenizer,
        reward_funcs = [
            xmlcount_reward_func,
            soft_format_reward_func,
            strict_format_reward_func,
            answer_type_reward_func,
            answer_reward,
            reasoning_format_reward,
        ],
        args = training_args,
        train_dataset = train_dataset,
    )
    trainer.train()


    ############################ inference ############################
    text = tokenizer.apply_chat_template([
        {"role" : "user", "content" : "How many r's are in strawberry?"},
    ], tokenize = False, add_generation_prompt = True)

    from vllm import SamplingParams
    sampling_params = SamplingParams(
        temperature = 0.8,
        top_p = 0.95,
        max_tokens = 1024,
    )
    output = model.fast_generate(
        [text],
        sampling_params = sampling_params,
        lora_request = None,
    )[0].outputs[0].text

    # ################## lora save ##################
    # model.save_lora("grpo_saved_lora")

    # ################## save to float16
    # # Merge to 16bit
    # if False: model.save_pretrained_merged("model", tokenizer, save_method = "merged_16bit",)
    # if False: model.push_to_hub_merged("hf/model", tokenizer, save_method = "merged_16bit", token = "")

    # # Merge to 4bit
    # if False: model.save_pretrained_merged("model", tokenizer, save_method = "merged_4bit",)
    # if False: model.push_to_hub_merged("hf/model", tokenizer, save_method = "merged_4bit", token = "")

    # # Just LoRA adapters
    # if False:
    #     model.save_pretrained("model")
    #     tokenizer.save_pretrained("model")
    # if False:
    #     model.push_to_hub("hf/model", token = "")
    #     tokenizer.push_to_hub("hf/model", token = "")


if __name__=="__main__":
   parser = argparse.ArgumentParser()
   parser.add_argument("--train_arrow", type=str, default="train.jsonl")
   parser.add_argument("--validation_arrow", type=str, default=None)
   parser.add_argument("--output_ckpt_dir", type=str, default="/data/khkim/project/judge_research/train/ckpts/grpo_unsloth")
   parser.add_argument("--num_train_epochs", type=int, default=3)
   parser.add_argument("--max_seq_len", type=int, default=1024)
   parser.add_argument("--lora_rank", type=int, default=16)
   parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
   parser.add_argument("--max_prompt_length", type=int, default=3000)
   parser.add_argument("--max_completion_length", type=int, default=1024)
   parser.add_argument("--lr", type=float, default=5e-6)
   args = parser.parse_args()
   

   main(args)