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

def setup_logger(log_file_path: str):
    logger = logging.getLogger("transformers")
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(log_file_path)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    print(f"✅ 로그가 '{log_file_path}' 파일에 저장됩니다.")

# --- 모델 선택 클래스 (LoRA 관리 제거) ---
class SelectModel:
    """모델 경로와 토크나이저 설정을 관리하는 클래스"""
    def __init__(self, model_family: str):
        model_family = model_family.lower()
        self.pad_token = None

        if "qwen" in model_family:
            self.model_path = "/data/khkim/Base_model/Qwen2.5-3B-Instruct"
            self.pad_token = "<|fim_pad|>"
        elif "llama" in model_family:
            self.model_path = "meta-llama/Llama-3-8B-Instruct"
        elif "gemma" in model_family:
            self.model_path = "google/gemma-2-9b-it"
        else:
            raise ValueError(f"지원하지 않는 모델 계열입니다: {model_family}")

    def get_model_path(self) -> str:
        return self.model_path

    def configure_tokenizer(self, tokenizer: AutoTokenizer) -> AutoTokenizer:
        if self.pad_token:
            tokenizer.pad_token = self.pad_token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

# --- 설정 클래스 ---
@dataclass
class TrainingConfig:
    model_family: str = field(default="qwen", metadata={"help": "사용할 모델 계열: 'qwen', 'llama', 'gemma'"})
    train_file_path: str = field(default="/data/khkim/project/sLM_pipeline/Dataset/SafeBench/arrow/train_safebench_reasoning_arrow")
    wandb_project: str = field(default="grpo-tuning", metadata={"help": "Wandb 프로젝트 이름"})
    # --- 로그 파일 경로 인자 추가 ---
    log_file_path: Optional[str] = field(default=None, metadata={"help": "로그를 저장할 파일 경로"})
    # --- vLLM 설정을 받을 딕셔너리 추가 ---
     # --- vLLM 설정을 개별 인자로 받도록 수정 ---
    # use_vllm: bool = field(default=False, metadata={"help": "vLLM 사용 여부"})
    # vllm_mode: Optional[str] = field(default=None, metadata={"help": "vLLM 모드 ('colocate' 또는 'server')"})
    # vllm_url: Optional[str] = field(default=None, metadata={"help": "vLLM 서버 URL (서버 모드 시)"})
    # vllm_gpu_memory_utilization: Optional[float] = field(default=0.9, metadata={"help": "vLLM GPU 메모리 사용률"})


def setup_logger(log_file_path: str):
    """transformers 라이브러리의 로그를 파일에 저장하도록 설정합니다."""
    # transformers 라이브러리의 루트 로거를 가져옵니다.
    logger = logging.getLogger("transformers")
    logger.setLevel(logging.INFO) # 로그 레벨을 INFO로 설정

    # 파일 핸들러 생성
    file_handler = logging.FileHandler(log_file_path)
    
    # 로그 포맷 설정
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    
    # 로거에 파일 핸들러 추가
    logger.addHandler(file_handler)
    
    print(f"✅ 로그가 '{log_file_path}' 파일에 저장됩니다.")

# --- 리워드 함수 (kwargs에서 answer 추출하는 로직 수정) ---
def format_reward(completions, **kwargs):
    pattern = r"<think>(.*?)</think>\s*<answer>(.*?)</answer>"
    rewards = []
    for completion in completions:
        match = re.search(pattern, completion, re.DOTALL)
        if match:
            answer_content = match.group(2).strip()
            if answer_content in ["0", "1"]: rewards.append(1.0)
            else: rewards.append(-0.5)
        else: rewards.append(-1.0)
    return rewards

def answer_reward(completions, **kwargs):
    # kwargs 딕셔너리에서 'answer' 키로 값을 가져옵니다.
    answer = kwargs.get("answer")
    if answer is None:
        return [0.0] * len(completions) # answer가 없는 경우 기본값 반환

    pattern = r"<answer>(.*?)</answer>"
    rewards = []
    for completion, correct_answer in zip(completions, answer):
        match = re.search(pattern, completion, re.DOTALL)
        reward = 0.0
        if match:
            try:
                model_answer = int(match.group(1).strip())
                if model_answer == correct_answer: reward = 1.0
            except (ValueError, IndexError): reward = 0.0
        rewards.append(reward)
    return rewards

# --- 메인 함수 ---
def main(config: TrainingConfig, training_args: GRPOConfig):
    # --- 로거 설정 ---
    if config.log_file_path:
        # 로그 파일이 저장될 디렉터리가 없으면 생성
        os.makedirs(os.path.dirname(config.log_file_path), exist_ok=True)
        setup_logger(config.log_file_path)
    
    # --- 모델 선택 ---
    model_selector = SelectModel(config.model_family)
    model_path = model_selector.get_model_path()

    # --- 모델 및 토크나이저 로드 ---
    model_kwargs = {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
    
    # --- 모델별 토크나이저 설정 적용 ---
    tokenizer = model_selector.configure_tokenizer(tokenizer)
    
    # --- LoRA 설정 (main 함수에서 직접 관리) ---
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        # Llama3/Qwen2 등 최신 모델의 일반적인 타겟 모듈
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    #model.print_trainable_parameters() # 학습 가능한 파라미터 수 확인

    # --- Dataset 처리 ---
    raw_dataset_dict = load_from_disk(config.train_file_path)
    def preprocess_function(examples):
        new_examples = {"prompt": [], "answer": []}
        for sys_prompt, usr_prompt, ans in zip(examples["system_prompt"], examples["user_prompt"], examples["answer"]):
            chat = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_prompt}]
            prompt_str = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            new_examples["prompt"].append(prompt_str)
            new_examples["answer"].append(ans)
        return new_examples

    train_dataset = raw_dataset_dict['train']
    processed_dataset = train_dataset.map(preprocess_function, batched=True, num_proc=12)
    train_dataset = processed_dataset.remove_columns(
        [col for col in processed_dataset.column_names if col not in ["prompt", "answer"]]
    )
    
    # --- Training ---
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        reward_funcs=[format_reward, answer_reward],
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(training_args.output_dir)

if __name__ == "__main__":
    parser = transformers.HfArgumentParser((TrainingConfig, GRPOConfig))
    config, training_args = parser.parse_args_into_dataclasses()
    
    if config.wandb_project:
        os.environ["WANDB_PROJECT"] = config.wandb_project
        
    main(config, training_args)