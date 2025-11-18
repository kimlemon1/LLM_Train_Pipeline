from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel
import os
# 1. 경로 설정
BASE_MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct" 

ADAPTOR_PATH = '/data/khkim/project/judge_research/train/ckpts/qwen2.5-7b-sft-for-grpo-lora64-20250818_165505/checkpoint-51'
MERGED_PATH = ADAPTOR_PATH + '-merged'


# 2. 베이스 모델을 먼저 로드합니다.
print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

# 3. [수정] 이미 로드된 `base_model` 객체 위에 어댑터를 로드합니다.
print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTOR_PATH, trust_remote_code=True)

# 4. 어댑터 가중치를 베이스 모델에 병합합니다.
print("Merging adapter weights...")
merged_model = model.merge_and_unload()

# 5. 토크나이저를 로드하고 설정을 수정합니다.
tok = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, padding_side="left")
if 'gemma' in BASE_MODEL_PATH.lower():
    tok.eos_token = "<end_of_turn>"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
model.config.eos_token_id = tok.convert_tokens_to_ids("<end_of_turn>")

# 6. 병합된 모델과 토크나이저를 새로운 경로에 저장합니다.
print(f"Saving merged model and tokenizer to {MERGED_PATH}...")
merged_model.save_pretrained(MERGED_PATH)
tok.save_pretrained(MERGED_PATH)

print("Merge and save complete.")