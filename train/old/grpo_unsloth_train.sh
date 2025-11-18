
#!/bin/bash
# 타임스탬프를 사용하여 체크포인트 디렉토리 이름을 고유하게 생성합니다.
uid="$(date +%Y%m%d_%H%M%S)"
CKPT_DIR="/data/khkim/project/judge_research/train/ckpts/Unsloth_qwen2.5-7B-Instruct-grpo_${uid}"

# accelerate launch 명령어로 Python 스크립트를 실행합니다.

python    grpo_unsloth_train.py \
    --train_arrow "/data/khkim/project/judge_research/dataset/arrow/stratified_sampled_dataset_gpt41_8423_arrow" \
    --output_ckpt_dir "${CKPT_DIR}" \
    --num_train_epochs 1 \
    --max_seq_len 3500 \
    --lora_rank 32 \
    --model_name "unsloth/Qwen2.5-7B-Instruct-bnb-4bit" \
    --max_prompt_length 3000 \
    --max_completion_length 1024 \
    
# vllm serve unsloth/Qwen2.5-7B-Instruct-bnb-4bit --port 7745 --quantization bitsandbytes --load-format bitsandbytes : inference 시 사용?
