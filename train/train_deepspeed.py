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
import gc
from utils.chat_formatters import ChatFormatterFactory
from utils.reward_functions import format_reward, tag_count_reward, answer_reward, category_f1_score
from utils.lora_utils import get_lora_model
from utils.logging_utils import setup_logger

@dataclass
class TrainingConfig:
    model_path: str = field(metadata={"help": "The path or hub ID of the pre-trained model."})
    train_file_path: str = field(default="/data/khkim/project/sLM_pipeline/Dataset/SafeBench/arrow/train_safebench_reasoning_arrow")
    wandb_project: str = field(default="grpo-tuning", metadata={"help": "Wandb 프로젝트 이름"})
    log_file_path: Optional[str] = field(default=None, metadata={"help": "로그를 저장할 파일 경로"})
    use_lora: bool = field(default=True, metadata={"help": "Whether to use LoRA for training."})
    prompt_length_filtering: int = field(default=4800, metadata={"help": "Maximum length of the combined system and user prompt for filtering."})
    chat_template_family: str = field(
        default="auto",
        metadata={"help": "Chat template family to use (auto, qwen, gemma, gpt, default)."},
    )


@dataclass
class CustomGRPOConfig(GRPOConfig):
    optim: str = field(
        default="adamw_torch", 
        metadata={"help": "Use plain torch AdamW (no bitsandbytes)"}
    )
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
    
    chat_formatter = ChatFormatterFactory.get_formatter(model_path, config.chat_template_family)

    if config.use_lora:
        model = get_lora_model(model, training_args.lora_r, training_args.lora_alpha, training_args.lora_dropout)

    raw_dataset_dict = load_from_disk(config.train_file_path)

   
    def preprocess_function(examples):
        new_examples = {"prompt": [], "answer": [], "task": []}
        for sys_prompt, usr_prompt, ans, task_type in zip(
            examples["system_prompt"], examples["user_prompt"], examples["answer"], examples["task"]
        ):
            chat = chat_formatter.format(sys_prompt, usr_prompt)
            new_examples["prompt"].append(chat)
            new_examples["answer"].append(ans)
            new_examples["task"].append(task_type)
        return new_examples

    train_dataset = raw_dataset_dict['train']
    # filter by prompt length
    dataset_filtered = train_dataset.filter(lambda example: len(tokenizer.encode(example['user_prompt']+example['system_prompt'])) <= config.prompt_length_filtering)
    # # sample last 1000 examples for validation
    # dataset_filtered = train_dataset.select(range(len(train_dataset)-1000, len(train_dataset)))

    columns_to_remove = [col for col in dataset_filtered.column_names if col not in ["system_prompt", "user_prompt", "answer", "task"]]

    dataset_filtered = dataset_filtered.map(
        preprocess_function,
        batched=True,
        num_proc=12,
        # 전처리 후 남길 컬럼이 아니라, 전처리 전 원본에서 제거할 컬럼을 지정합니다.
        # preprocess_function에서 prompt, answer, task가 새로 생기므로 기존 컬럼은 제거해도 됩니다.
        remove_columns=dataset_filtered.column_names 
    )

    # 혹시 preprocess_function에서 의도치 않게 추가된 컬럼이 있을 수 있으니 최종적으로 한 번 더 정리
    final_columns = ["prompt", "answer", "task"]
    dataset_filtered = dataset_filtered.select_columns(final_columns)
    test_dataset = dataset_filtered.shuffle(seed=42).select(range(200))
    ####### mem opt ##########
    del raw_dataset_dict
    gc.collect()
    torch.cuda.empty_cache()
    ##############
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset_filtered,
        reward_funcs=[format_reward, tag_count_reward, answer_reward, category_f1_score],
        processing_class=tokenizer,
        eval_dataset=test_dataset
    )
    trainer.train()
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)

if __name__ == "__main__":
    parser = transformers.HfArgumentParser((TrainingConfig, CustomGRPOConfig))
    config, training_args = parser.parse_args_into_dataclasses()
    
    if config.wandb_project:
        os.environ["WANDB_PROJECT"] = config.wandb_project
    main(config, training_args)
