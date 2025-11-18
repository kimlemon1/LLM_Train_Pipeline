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
from trl import GRPOConfig, GRPOTrainer
from typing import Optional
from transformers import TrainerCallback, TrainingArguments, TrainerState, TrainerControl
import wandb

from utils.reward_functions import format_reward, tag_count_reward, answer_reward, category_f1_score
from utils.lora_utils import get_lora_model
from utils.logging_utils import setup_logger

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


@dataclass
class TrainingConfig:
    model_path: str = field(metadata={"help": "The path or hub ID of the pre-trained model."})
    train_file_path: str = field(default="/data/khkim/project/sLM_pipeline/Dataset/SafeBench/arrow/train_safebench_reasoning_arrow")
    wandb_project: str = field(default="grpo-tuning", metadata={"help": "Wandb 프로젝트 이름"})
    log_file_path: Optional[str] = field(default=None, metadata={"help": "로그를 저장할 파일 경로"})
    use_lora: bool = field(default=True, metadata={"help": "Whether to use LoRA for training."})
    prompt_length_filtering: int = field(default=4800, metadata={"help": "Maximum length of the combined system and user prompt for filtering."})


@dataclass
class CustomGRPOConfig(GRPOConfig):
    lora_r: int = field(default=8, metadata={"help": "LoRA r dimension"})
    lora_alpha: int = field(default=16, metadata={"help": "LoRA alpha"})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout"})


def main(config: TrainingConfig, training_args: CustomGRPOConfig):
    if config.log_file_path:
        setup_logger(config.log_file_path)
    
    model_path = config.model_path

    model_kwargs = {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
    
    if "qwen" in model_path.lower():
        tokenizer.pad_token = "<|fim_pad|>"
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if config.use_lora:
        model = get_lora_model(model, training_args.lora_r, training_args.lora_alpha, training_args.lora_dropout)

    raw_dataset_dict = load_from_disk(config.train_file_path)

   
    def preprocess_function(examples):
        new_examples = {"prompt": [], "answer": [], "task": []}
        for sys_prompt, usr_prompt, ans, task_type in zip(
            examples["system_prompt"], examples["user_prompt"], examples["answer"], examples["task"]
        ):
            chat = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_prompt}]
            new_examples["prompt"].append(chat)
            new_examples["answer"].append(ans)
            new_examples["task"].append(task_type)
        return new_examples

    train_dataset = raw_dataset_dict['train']
    # filter by prompt length
    dataset_filtered = train_dataset.filter(lambda example: len(tokenizer.encode(example['user_prompt']+example['system_prompt'])) <= config.prompt_length_filtering)
    # # sample last 1000 examples for validation
    # dataset_filtered = train_dataset.select(range(len(train_dataset)-1000, len(train_dataset)))

    required_columns = ["system_prompt", "user_prompt", "answer", "task"]
    for col in required_columns:
        if col not in dataset_filtered.column_names:
            raise ValueError(f"Missing required column: {col}")

    processed_dataset = dataset_filtered.map(preprocess_function, batched=True, num_proc=12)
    dataset_filtered = processed_dataset.remove_columns(
        [col for col in processed_dataset.column_names if col not in ["prompt", "answer", "task"]]
    )
    
    test_dataset = dataset_filtered.shuffle(seed=42).select(range(200))
    
    sample_prompt = test_dataset[0]['prompt']
    sample_generation_callback = SampleGenerationCallback(tokenizer=tokenizer, sample_prompt=sample_prompt)
    
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset_filtered,
        reward_funcs=[format_reward, tag_count_reward, answer_reward, category_f1_score],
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
        print(f"ERROR occurred in grpo_lora: {e}")
