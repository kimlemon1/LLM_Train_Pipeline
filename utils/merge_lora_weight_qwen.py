from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel
import os

# 1. 경로 설정
BASE_MODEL_PATH = "Qwen/Qwen2.5-14B-Instruct" 
ADAPTOR_PATH_LS = ['/data/khkim/judge_research/train/ckpts/qwen2.5_14b_instruct_kor_safebench_SFT/checkpoint-45003'
]
for ADAPTOR_PATH in ADAPTOR_PATH_LS:
    MERGED_PATH = ADAPTOR_PATH + '-merged'

    # 2. 베이스 모델을 먼저 로드합니다.
    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # 3. 이미 로드된 `base_model` 객체 위에 어댑터를 로드합니다.
    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, ADAPTOR_PATH, trust_remote_code=True)

    # 4. 어댑터 가중치를 베이스 모델에 병합합니다.
    print("Merging adapter weights...")
    merged_model = model.merge_and_unload()

    # 5. [수정] 토크나이저를 로드하고 Qwen 모델에 맞게 설정을 수정합니다.
    print("Loading and configuring tokenizer for Qwen...")
    tok = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH, 
        padding_side="left", 
        trust_remote_code=True
    )

    # Qwen 모델은 pad_token이 None인 경우가 많아 직접 설정해 줍니다.
    # 이전 훈련 스크립트에서 사용한 것과 동일하게 '<|fim_pad|>'로 설정합니다.
    if tok.pad_token is None:
        print("Pad token is not set. Setting to '<|fim_pad|>'.")
        tok.pad_token = '<|fim_pad|>'
        
    # 6. 병합된 모델과 토크나이저를 새로운 경로에 저장합니다.
    print(f"Saving merged model and tokenizer to {MERGED_PATH}...")
    merged_model.save_pretrained(MERGED_PATH)
    tok.save_pretrained(MERGED_PATH)

    print("Merge and save complete.")