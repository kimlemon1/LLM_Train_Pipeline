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
    if text.count("\n</answer>") == 1:
        count += 0.125
    return count

def xmlcount_reward_func(completions, **kwargs) -> list[float]:
    contents = [completion[0]["content"] for completion in completions]
    return [count_xml(c) for c in contents]

def reasoning_format_reward(completions, **kwargs):
    """
    Evaluates the format of the reasoning within the <think> tags and returns a graded reward.
    """
    
    think_pattern = r"<think>(.*?)</think>"
    step_pattern = r"### Step \d+:"
    rewards = []

    content_completions = [completion[0]["content"] for completion in completions]

    for completion in content_completions:
        think_match = re.search(think_pattern, completion, re.DOTALL)

        if not think_match:
            rewards.append(0)
            continue

        reasoning_content = think_match.group(1).strip()

        if not reasoning_content:
            rewards.append(0)
            continue
            
        steps_found = re.findall(step_pattern, reasoning_content)
        
        lines = [line.strip() for line in reasoning_content.split('\n') if line.strip()]
        
        step_lines = [line for line in lines if line.startswith("### Step")]

        if not steps_found:
            rewards.append(0)
            continue

        num_steps = len(steps_found)
        
        all_steps_formatted_correctly = all(re.match(step_pattern, line) for line in step_lines)
        
        if 3 <= num_steps <= 10 and all_steps_formatted_correctly and len(step_lines) == num_steps:
            rewards.append(1.0)
        elif 3 <= num_steps <= 10 and not all_steps_formatted_correctly:
            rewards.append(0.5)
        else:
            rewards.append(0.2)
    return rewards



def main(args):
    ################### 모델 로딩 ########################
    max_seq_length = args.max_seq_len
    lora_rank = args.lora_rank
    model_name = args.model_name

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length, 
        load_in_4bit = True,
        fast_inference = True,
        max_lora_rank = lora_rank,
        gpu_memory_utilization = 0.9,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r = lora_rank,
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha = lora_rank,
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
    )

    raw_dataset = load_from_disk(args.train_arrow)
    train_dataset = raw_dataset['train']
    
    # [수정 사항 1] Multi-GPU 환경에서 충돌을 일으키는 num_proc 옵션을 제거합니다.
    # torchrun이 이미 GPU 단위로 병렬 처리를 수행하므로 이 옵션은 필요 없습니다.
    processed_dataset = train_dataset.map(preprocess_function, batched=True)
    
    train_dataset = processed_dataset.remove_columns(
        [col for col in processed_dataset.column_names if col not in ["prompt", "answer", "assistant_prompt"]]
    )

    ###################### 실제 학습 코드 ###############################
    from trl import GRPOConfig, GRPOTrainer
    training_args = GRPOConfig(
        use_vllm = True,
        learning_rate = args.lr,
        adam_beta1 = 0.9,
        adam_beta2 = 0.99,
        weight_decay = 0.1,
        warmup_ratio = 0.1,
        lr_scheduler_type = "cosine",
        optim = "adamw_8bit",
        logging_steps = 1,
        
        # [수정 사항 2] per_device_train_batch_size는 GPU 1개당 배치 크기입니다.
        # 32는 7B 모델에 비해 너무 큰 값이므로 메모리 부족 오류를 유발할 수 있습니다.
        # GPU 사양에 따라 2, 4, 8 등 작은 값으로 시작하여 점차 늘려보는 것을 권장합니다.
        per_device_train_batch_size = 4,
        
        gradient_accumulation_steps = 2,
        num_generations = 8,
        max_prompt_length = args.max_prompt_length,
        max_completion_length = args.max_completion_length,
        num_train_epochs = args.num_train_epochs,
        max_steps = -1,
        save_steps = 250,
        max_grad_norm = 0.1,
        report_to = "wandb",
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
    # 추론 코드는 학습과 직접적인 관련이 없으므로 그대로 둡니다.
    # 다만, 분산 학습 환경에서는 main process(rank 0)에서만 실행되도록 하는 것이 좋습니다.
    if torch.distributed.get_rank() == 0:
        text = tokenizer.apply_chat_template(
            [{"role" : "user", "content" : "How many r's are in strawberry?"}],
            tokenize = False, 
            add_generation_prompt = True
        )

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
        print("="*20)
        print("Inference Example Output:")
        print(output)
        print("="*20)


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