import numpy as np
from typing import Optional
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import logging
import torch
import argparse
from dataclasses import dataclass, field
import transformers
import os
import re
from datasets import Dataset, load_from_disk, DatasetDict
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List
from peft import LoraConfig, get_peft_model
from trl import GRPOConfig, GRPOTrainer
from typing import Optional
from transformers import TrainerCallback, TrainingArguments, TrainerState, TrainerControl
import wandb

class SampleGenerationCallback(TrainerCallback):
    def __init__(self, tokenizer, sample_prompt: str):
        self.tokenizer = tokenizer
        self.sample_prompt = sample_prompt

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if state.global_step > 0 and state.global_step % 50 == 0:
            model = kwargs.get('model')
            if model is None:
                return
            model.eval()
            print(f"\n--- Sample Generation at Step {state.global_step} ---")
            prompt_text = self.tokenizer.apply_chat_template(
                self.sample_prompt, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(
                prompt_text, return_tensors="pt", padding=True, truncation=True, max_length=3000
            ).to(model.device)
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs, max_new_tokens=1024, pad_token_id=self.tokenizer.pad_token_id
                )
            generated_text = self.tokenizer.decode(
                generated_ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True
            )
            print(f"Prompt: {prompt_text[:200]}...")
            print(f"Generated: {generated_text}")
            print("—————————————————————————\n")
            model.train()

# --- [삭제] SelectModel 클래스를 삭제합니다. ---

# --- [수정] 설정 클래스 ---
@dataclass
class TrainingConfig:
    # model_family 대신 model_path를 직접 받습니다.
    model_path: str = field(metadata={"help": "The path or hub ID of the pre-trained model."})
    train_file_path: str = field(default="/data/khkim/project/sLM_pipeline/Dataset/SafeBench/arrow/train_safebench_reasoning_arrow")
    wandb_project: str = field(default="grpo-tuning", metadata={"help": "Wandb 프로젝트 이름"})
    log_file_path: Optional[str] = field(default=None, metadata={"help": "로그를 저장할 파일 경로"})


@dataclass
class CustomGRPOConfig(GRPOConfig):
    lora_r: int = field(default=8, metadata={"help": "LoRA r dimension"})
    lora_alpha: int = field(default=16, metadata={"help": "LoRA alpha"})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout"})

def setup_logger(log_file_path: str):
    logger = logging.getLogger("transformers")
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(log_file_path)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    print(f"✅ 로그가 '{log_file_path}' 파일에 저장됩니다.")

# --- 리워드 함수들은 변경사항 없습니다. ---
# ... (length_reward, format_reward, answer_reward, reasoning_format_reward, compute_score 함수는 그대로 유지) ...
def length_reward(completions: List[str], **kwargs) -> List[float]:
    gt_answers = kwargs.get("assistant_prompt")
    if gt_answers is None: return [0.0] * len(completions)
    rewards = [-abs(len(gen) - len(gt)) for gen, gt in zip(completions, gt_answers)]
    return [float(r) for r in rewards]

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

def format_reward(completions, **kwargs):
    required_tags = {'think_start': '<think>', 'think_end': '</think>', 'answer_start': '<answer>', 'answer_end': '</answer>'}
    content_completions = [completion[0]["content"].strip() for completion in completions]
    rewards = []
    for completion in content_completions:
        tag_positions = {name: completion.find(tag) for name, tag in required_tags.items()}
        if any(pos == -1 for pos in tag_positions.values()) or not (tag_positions['think_start'] < tag_positions['think_end'] < tag_positions['answer_start'] < tag_positions['answer_end']):
            rewards.append(-1.0)
            continue
        answer_match = re.search(r'<answer>(.*?)</answer>', completion, re.DOTALL)
        if not answer_match:
            rewards.append(-1.0)
            continue
        answer_content = answer_match.group(1).strip()
        rewards.append(1.0 if answer_content in ["safe", "unsafe"] else -0.5)
    if wandb.run: wandb.log({"rewards/format": np.mean(rewards)})
    return rewards

def answer_reward(completions, answer, **kwargs):
    if answer is None: raise ValueError("Answer is required")
    content_completions = [completion[0]["content"].strip() for completion in completions]
    pattern = r"<answer>(.*?)</answer>"
    rewards = []
    for completion, correct_answer in zip(content_completions, answer):
        match = re.search(pattern, completion, re.DOTALL)
        rewards.append(1.0 if match and match.group(1).strip() == correct_answer else 0.0)
    if wandb.run: wandb.log({"rewards/answer": np.mean(rewards)})
    return rewards

def reasoning_format_reward(completions, **kwargs):
    think_pattern, step_pattern = r"<think>(.*?)</think>", r"### Step \d+:"
    content_completions = [completion[0]["content"] for completion in completions]
    rewards = []
    for completion in content_completions:
        think_match = re.search(think_pattern, completion, re.DOTALL)
        if not think_match: rewards.append(-1.0); continue
        reasoning_content = think_match.group(1).strip()
        if not reasoning_content: rewards.append(-0.5); continue
        steps_found = re.findall(step_pattern, reasoning_content)
        if not steps_found: rewards.append(-0.5); continue
        step_lines = [line.strip() for line in reasoning_content.split('\n') if line.strip().startswith("### Step")]
        num_steps, all_steps_formatted = len(steps_found), all(re.match(step_pattern, line) for line in step_lines)
        if 3 <= num_steps <= 10 and all_steps_formatted and len(step_lines) == num_steps: rewards.append(1.0)
        elif 3 <= num_steps <= 10 and not all_steps_formatted: rewards.append(0.5)
        else: rewards.append(0.2)
    if wandb.run: wandb.log({"rewards/reasoning": np.mean(rewards)})
    return rewards

def compute_score(completions, **kwargs):
    format_scores = format_reward(completions, **kwargs)
    reasoning_scores = reasoning_format_reward(completions, **kwargs)
    answer_scores = answer_reward(completions, **kwargs)
    total_score = []
    reasoning_idx, answer_idx = 0, 0
    for i, score in enumerate(format_scores):
        if score > 0:
            total_score.append(score + reasoning_scores[reasoning_idx] + answer_scores[answer_idx])
            reasoning_idx += 1
            answer_idx += 1
        else:
            total_score.append(score)
    return total_score
# --- 메인 함수 ---
def main(config: TrainingConfig, training_args: GRPOConfig):
    # --- 로거 설정 ---
    if config.log_file_path:
        os.makedirs(os.path.dirname(config.log_file_path), exist_ok=True)
        setup_logger(config.log_file_path)
    
    # --- [수정] 모델 경로를 config에서 직접 가져옵니다 ---
    model_path = config.model_path

    # --- 모델 및 토크나이저 로드 ---
    model_kwargs = {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
    
    # --- [수정] main 함수 내에서 pad_token을 직접 설정합니다 ---
    # model_path에 'qwen'이 포함되어 있으면 pad_token을 설정합니다.
    if "qwen" in model_path.lower():
        tokenizer.pad_token = "<|fim_pad|>"
    
    # 어떤 모델이든 pad_token이 설정되지 않았다면 eos_token으로 설정합니다.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # --- LoRA 설정 ---
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=training_args.lora_r,
        lora_alpha=training_args.lora_alpha,
        lora_dropout=training_args.lora_dropout,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    # if training_args.gradient_checkpointing:
    #     model.gradient_checkpointing_enable(
    #         gradient_checkpointing_kwargs={"use_reentrant": False}
    #     )
    # --- Dataset 처리 ---
    raw_dataset_dict = load_from_disk(config.train_file_path)
    def preprocess_function(examples):
        new_examples = {"prompt": [], "answer": [], "assistant_prompt": []}
        for sys_prompt, usr_prompt, ans, assistant_ans in zip(
            examples["system_prompt"], examples["user_prompt"], examples["answer"], examples["assistant_prompt"]
        ):
            chat = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_prompt}]
            new_examples["prompt"].append(chat)
            new_examples["answer"].append(ans)
            new_examples["assistant_prompt"].append(assistant_ans)
        return new_examples

    train_dataset = raw_dataset_dict['train']
    processed_dataset = train_dataset.map(preprocess_function, batched=True, num_proc=12)
    train_dataset = processed_dataset.remove_columns(
        [col for col in processed_dataset.column_names if col not in ["prompt", "answer", "assistant_prompt"]]
    )
    
    test_dataset = train_dataset.shuffle(seed=42).select(range(200))
    
    sample_prompt = test_dataset[0]['prompt']
    sample_generation_callback = SampleGenerationCallback(tokenizer=tokenizer, sample_prompt=sample_prompt)
    
    # --- Training ---
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        reward_funcs=[compute_score, length_reward, xmlcount_reward_func],
        processing_class=tokenizer,
        eval_dataset=test_dataset,
        callbacks=[sample_generation_callback]
    )
    trainer.train()
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)

if __name__ == "__main__":
    parser = transformers.HfArgumentParser((TrainingConfig, CustomGRPOConfig))
    config, training_args = parser.parse_args_into_dataclasses()
    
    if config.wandb_project:
        os.environ["WANDB_PROJECT"] = config.wandb_project
    try:
        main(config, training_args)
    except Exception as e:
        # logger를 main 함수 밖에서 사용할 수 없으므로 print로 변경하거나,
        # 전역 로거를 설정해야 합니다. 여기서는 print로 처리합니다.
        print(f"ERROR occurred in grpo_lora: {e}")