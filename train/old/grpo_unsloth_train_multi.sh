#!/bin/bash

# Tokenizer의 불필요한 병렬 처리를 비활성화하여 충돌을 방지합니다.
export TOKENIZERS_PARALLELISM=false

# 사용할 GPU 개수를 설정합니다.
NUM_GPUS=2

# 타임스탬프를 사용하여 체크포인트 디렉토리 이름을 고유하게 생성합니다.
uid="$(date +%Y%m%d_%H%M%S)"
CKPT_DIR="/data/khkim/project/judge_research/train/ckpts/Unsloth_qwen2.5-7B-Instruct-grpo_${uid}"

# torchrun 명령어로 Python 스크립트를 2개의 GPU에서 실행합니다.
torchrun --nproc-per-node ${NUM_GPUS} grpo_unsloth_train_multi.py \
    --train_arrow "/data/khkim/project/judge_research/dataset/arrow/stratified_sampled_dataset_gpt41_8423_arrow" \
    --output_ckpt_dir "${CKPT_DIR}" \
    --num_train_epochs 1 \
    --max_seq_len 3500 \
    --lora_rank 32 \
    --model_name "unsloth/Qwen2.5-7B-Instruct-bnb-4bit" \
    --max_prompt_length 3000 \
    --max_completion_length 1024