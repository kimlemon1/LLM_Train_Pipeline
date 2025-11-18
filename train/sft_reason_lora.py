import os
import numpy as np
from peft import LoraConfig, get_peft_model
import torch
from dataclasses import dataclass, field, asdict
from typing import Optional
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
from datasets import load_dataset, concatenate_datasets, DatasetDict, load_from_disk
import transformers
import trl
from transformers import EarlyStoppingCallback
from transformers.trainer_utils import EvalPrediction
import re
from trl import SFTTrainer
from transformers import TrainerCallback
import wandb


class LogEarlyStoppingToWandbCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if control.should_training_stop:
            message = f"✅ [EarlyStopping] Triggered at epoch {state.epoch}: no improvement in validation loss."
            print(message)
            if wandb.run is not None:
                wandb.log({
                    "early_stopping_triggered": True,
                    "early_stopping_epoch": state.epoch,
                    "best_eval_loss": metrics.get("eval_loss", None),
                    "train_step": state.global_step,
                })
                wandb.alert(
                    title="📉 Early Stopping Triggered",
                    text=message
                )

@dataclass
class TrainingConfig:
    model_name: str = field(default='google/gemma-3-12b-it')
    block_size: int = field(default=20000)
    wandb_project: Optional[str] = field(default="qwen-sft-reason-lora")
    wandb_entity: Optional[str] = field(default="ki5477")
    train_file_path: Optional[str] = field(default="/data/khkim/Dataset/SafeBench/traintest/safebench_ft_h_revised_0715_arrow")
    dagger: bool = field(default=False)
    use_early_stopping: bool = field(default=False)
    early_stopping_patience: int = field(default=2)
    early_stopping_threshold: float = field(default=0.0)
    # --- 💡 수정된 부분 시작 ---
    use_lora: bool = field(default=False, metadata={"help": "Whether to use LoRA for training."})
    # --- 💡 수정된 부분 끝 ---

    def __post_init__(self):
        os.environ['WANDB_PROJECT'] = self.wandb_project

def train():
    parser = transformers.HfArgumentParser((TrainingConfig, trl.SFTConfig))
    config, args = parser.parse_args_into_dataclasses()
    log_config = {**asdict(config), **asdict(args)}
    logging.info(f"Training config: {log_config}")

    # --- 💡 수정된 부분 시작 ---
    # use_lora 플래그에 따라 peft_config를 조건부로 설정
    peft_config = None
    if config.use_lora:
        logging.info("✅ LoRA is enabled for this training run.")
        peft_config = LoraConfig(
            peft_type="LORA",
            task_type="CAUSAL_LM",
            inference_mode=False,
            r=64, 
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_alpha=32,
            lora_dropout=0.1,
            fan_in_fan_out=False,
            bias="none",
        )
    else:
        logging.info("🚀 LoRA is disabled. Performing full fine-tuning.")
    
    # 모델 로딩은 동일
    model = transformers.AutoModelForCausalLM.from_pretrained(
        config.model_name, 
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    # SFTTrainer가 peft_config를 처리하므로 get_peft_model 호출은 제거합니다.
    # --- 💡 수정된 부분 끝 ---

    tokenizer = transformers.AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    if "llama" in config.model_name.lower():
        instruction_template = "<|start_header_id|>user<|end_header_id|>"
        response_template = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        tokenizer.pad_token = "<|reserved_special_token_5|>"
    elif "qwen" in config.model_name.lower():
        instruction_template = "<|im_start|>user"
        response_template = "<|im_start|>assistant\n"
        tokenizer.pad_token = "<|fim_pad|>"
    elif "gemma" in config.model_name.lower():
        instruction_template = "<bos><start_of_turn>user"
        response_template = "<start_of_turn>model\n"

    collator = trl.DataCollatorForCompletionOnlyLM(
        instruction_template=instruction_template,
        response_template=response_template,
        tokenizer=tokenizer,
        mlm=False
    )
    args.dataset_text_field = 'text'
    args.max_length = config.block_size
    
    dataset = load_from_disk(config.train_file_path)
    if 'train' in dataset:
        dataset = dataset['train']
    
    def get_text(example):
        if "system_prompt" in example and example["system_prompt"] != None:
            example['text'] = tokenizer.apply_chat_template([{'role':'system', 'content':example['system_prompt'].strip()},
                                            {'role':'user', 'content':example['user_prompt'].strip()},
                                            {'role':'assistant', 'content':example['assistant_prompt'].strip()}], tokenize=False)
        else:
            example['text'] = tokenizer.apply_chat_template([{'role':'user', 'content':example['user_prompt'].strip()},
                                            {'role':'assistant', 'content':example['assistant_prompt'].strip()}], tokenize=False)
        return example
    
    dataset = DatasetDict({'train':dataset.map(get_text, num_proc=52)})
    dataset = dataset.filter(lambda x: len(tokenizer.encode(x['text'])) <= args.max_length)
    print(f"필터링 후 데이터셋 크기: {len(dataset['train'])}")

    trainer_callbacks = []
    if getattr(config, "use_early_stopping", False):
        early_stop = EarlyStoppingCallback(
            early_stopping_patience=getattr(config, "early_stopping_patience", 2),
            early_stopping_threshold=getattr(config, "early_stopping_threshold", 0.0)
        )
        trainer_callbacks.append(early_stop)
    trainer_callbacks.append(LogEarlyStoppingToWandbCallback())

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset['train'],
        eval_dataset=dataset['test'] if 'test' in dataset else dataset['train'],
        args=args,
        data_collator=collator,
        peft_config=peft_config,  # <-- 💡 peft_config를 여기에 전달 (None일 경우 Full-finetuning)
        callbacks=trainer_callbacks,
    )
    trainer.train()
    trainer.save_model(output_dir=args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    trainer.accelerator.wait_for_everyone()
    
if __name__ == "__main__":
    train()