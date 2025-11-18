import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import os
from dataclasses import dataclass, field
from typing import Optional, List

from unsloth import FastLanguageModel  # Must be imported before transformers/trl for patching

import torch
from datasets import load_from_disk
from transformers import TrainerCallback, TrainingArguments, TrainerState, TrainerControl
import transformers
from trl import GRPOConfig, GRPOTrainer
import wandb

from utils.reward_functions import (
    format_reward,
    tag_count_reward,
    answer_reward,
    category_f1_score,
)
from utils.logging_utils import setup_logger


class SampleGenerationCallback(TrainerCallback):
    """Generate a sample completion every few logging steps to sanity-check training."""

    def __init__(self, tokenizer, sample_prompt, log_interval: int = 50, max_new_tokens: int = 512):
        self.tokenizer = tokenizer
        self.sample_prompt = sample_prompt
        self.log_interval = log_interval
        self.max_new_tokens = max_new_tokens

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if (
            not self.sample_prompt
            or self.log_interval <= 0
            or state.global_step == 0
            or state.global_step % self.log_interval != 0
        ):
            return
        model = kwargs.get("model")
        if model is None:
            return
        model.eval()
        prompt_text = self.tokenizer.apply_chat_template(
            self.sample_prompt, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=3000,
        ).to(model.device)
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generated_text = self.tokenizer.decode(
            generated_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        print(f"\n--- Sample @ step {state.global_step} ---")
        print(generated_text)
        print("—————————————————————————\n")
        model.train()


class EnsureConfigCallback(TrainerCallback):
    """Expose base-model config on DDP-wrapped modules so Unsloth's trainer can read it."""

    @staticmethod
    def _attach_config(model):
        if model is None:
            return
        base_model = getattr(model, "module", model)
        config = getattr(base_model, "config", None)
        if config is not None:
            setattr(model, "config", config)

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self._attach_config(kwargs.get("model"))

    def on_step_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        # Defensive: make sure late-wrapped models still expose config.
        self._attach_config(kwargs.get("model"))


@dataclass
class TrainingConfig:
    train_file_path: str = field(
        default="/data/khkim/project/judge_research/final_dataset/arrow/ablation_train/context_diff/task1_wildguard_None_arrow",
        metadata={"help": "Path to the Arrow dataset directory produced by datasets.load_from_disk."},
    )
    wandb_project: Optional[str] = field(default="grpo-tuning")
    log_file_path: Optional[str] = field(default=None)
    prompt_length_filtering: int = field(default=4800)
    eval_subset_size: int = field(default=200)
    sample_log_interval: int = field(default=50, metadata={"help": "Global-step interval for sample generations."})


@dataclass
class UnslothModelConfig:
    model_name: str = field(default="unsloth/gpt-oss-20b")
    max_seq_length: int = field(default=768)
    load_in_4bit: bool = field(default=True)
    offload_embedding: bool = field(
        default=False,
        metadata={
            "help": "Keep False when using multi-GPU/DDP; enabling CPU offload mixes devices and breaks DDP."
        },
    )
    lora_rank: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.0)
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    use_gradient_checkpointing: str = field(default="unsloth")
    random_state: int = field(default=3407)


@dataclass
class CustomGRPOConfig(GRPOConfig):
    """Extends GRPOConfig while leaving LoRA settings to Unsloth."""


def load_unsloth_model(model_cfg: UnslothModelConfig):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_cfg.model_name,
        max_seq_length=model_cfg.max_seq_length,
        load_in_4bit=model_cfg.load_in_4bit,
        offload_embedding=model_cfg.offload_embedding,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=model_cfg.lora_rank,
        target_modules=model_cfg.target_modules,
        lora_alpha=model_cfg.lora_alpha,
        lora_dropout=model_cfg.lora_dropout,
        use_gradient_checkpointing=model_cfg.use_gradient_checkpointing,
        random_state=model_cfg.random_state,
    )
    return model, tokenizer


def _count_tokens(tokenizer, text: str) -> int:
    """Handle both plain tokenizers and multimodal processors (e.g., Gemma)."""
    if hasattr(tokenizer, "encode") and callable(tokenizer.encode):
        return len(tokenizer.encode(text))
    inner_tokenizer = getattr(tokenizer, "tokenizer", None)
    if inner_tokenizer is not None and hasattr(inner_tokenizer, "encode"):
        return len(inner_tokenizer.encode(text))
    text_tokenizer = getattr(tokenizer, "text_tokenizer", None)
    if text_tokenizer is not None and hasattr(text_tokenizer, "encode"):
        return len(text_tokenizer.encode(text))
    raise AttributeError("Tokenizer/processor does not expose an encode method.")


def prepare_datasets(tokenizer, cfg: TrainingConfig):
    raw_dataset_dict = load_from_disk(cfg.train_file_path)
    if "train" not in raw_dataset_dict:
        raise ValueError("Loaded dataset must contain a 'train' split.")
    train_dataset = raw_dataset_dict["train"]

    def prompt_length_filter(example):
        combined = example["system_prompt"] + example["user_prompt"]
        return _count_tokens(tokenizer, combined) <= cfg.prompt_length_filtering

    filtered_dataset = train_dataset.filter(prompt_length_filter)

    def preprocess_function(examples):
        new_examples = {"prompt": [], "answer": [], "task": []}
        for sys_prompt, usr_prompt, ans, task_type in zip(
            examples["system_prompt"], examples["user_prompt"], examples["answer"], examples["task"]
        ):
            chat = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": usr_prompt},
            ]
            new_examples["prompt"].append(chat)
            new_examples["answer"].append(ans)
            new_examples["task"].append(task_type)
        return new_examples

    processed_dataset = filtered_dataset.map(
        preprocess_function, batched=True, num_proc=8, remove_columns=filtered_dataset.column_names
    )
    processed_dataset = processed_dataset.select_columns(["prompt", "answer", "task"])

    eval_subset = min(cfg.eval_subset_size, len(processed_dataset))
    eval_dataset = processed_dataset.shuffle(seed=42).select(range(eval_subset)) if eval_subset > 0 else None
    return processed_dataset, eval_dataset


def main(run_cfg: TrainingConfig, model_cfg: UnslothModelConfig, training_args: CustomGRPOConfig):
    if run_cfg.log_file_path:
        setup_logger(run_cfg.log_file_path)

    if run_cfg.wandb_project:
        os.environ.setdefault("WANDB_PROJECT", run_cfg.wandb_project)

    model, tokenizer = load_unsloth_model(model_cfg)

    train_dataset, eval_dataset = prepare_datasets(tokenizer, run_cfg)

    callbacks = []
    callbacks.append(EnsureConfigCallback())
    if eval_dataset is not None and len(eval_dataset) > 0 and run_cfg.sample_log_interval > 0:
        callbacks.append(
            SampleGenerationCallback(
                tokenizer=tokenizer,
                sample_prompt=eval_dataset[0]["prompt"],
                log_interval=run_cfg.sample_log_interval,
            )
        )

    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        reward_funcs=[format_reward, tag_count_reward, answer_reward, category_f1_score],
        processing_class=tokenizer,
        eval_dataset=eval_dataset,
        callbacks=callbacks,
    )
    trainer.train()
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    parser = transformers.HfArgumentParser((TrainingConfig, UnslothModelConfig, CustomGRPOConfig))
    run_cfg, model_cfg, training_args = parser.parse_args_into_dataclasses()
    try:
        main(run_cfg, model_cfg, training_args)
    except Exception as exc:
        print(f"ERROR occurred in grpo_unsloth: {exc}")
        raise
