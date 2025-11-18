from transformers import AutoTokenizer, AutoModel
import os
from unsloth import FastLanguageModel
load_unsloth_model_path = "/data/khkim/project/judge_research/train/ckpts/Unsloth_qwen2.5-7B-Instruct-grpo_20250823_032303/checkpoint-4000"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = load_unsloth_model_path,
    load_in_4bit = True,
)
model.save_pretrained_merged(load_unsloth_model_path+"-lora", tokenizer, save_method = "merged_16bit")