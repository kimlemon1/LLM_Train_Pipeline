#!/bin/bash

# export CUDA_VISIBLE_DEVICES=6
# trl vllm-serve --model <model_path> --port 한 다음 이 bash 파일 실행

# --- 로그 파일 설정 추가 ---
LOG_DIR="logs"
mkdir -p ${LOG_DIR}
LOG_FILE="${LOG_DIR}/grpo_training_$(date +%Y%m%d_%H%M%S).log"
MODEL_FAMILY="qwen"
TRAIN_FILE_PATH="/data/khkim/project/sLM_pipeline/Dataset/SafeBench/arrow/train_safebench_reasoning_arrow"
OUTPUT_DIR="/data/khkim/project/sLM_pipeline/models/grpo_${MODEL_FAMILY}_vllm_single"
FSDP_CONFIG_PATH="./fsdp_config_qwen.json"

# # RANK와 LOCAL_RANK를 모두 수동으로 설정
# export RANK=0
# export LOCAL_RANK=0
# export WORLD_SIZE=1
export CUDA_VISIBLE_DEVICES=3,4

accelerate launch --num_machines 1 --num_processes 2 --mixed_precision "bf16" \
     grpo_fsdp_vllm.py \
    --model_family ${MODEL_FAMILY} \
    --train_file_path ${TRAIN_FILE_PATH} \
    --output_dir ${OUTPUT_DIR} \
    --report_to "wandb" \
    --run_name "grpo-${MODEL_FAMILY}-vllm-single" \
    --log_file_path ${LOG_FILE} \
    --num_generations 8\
    \
    --num_train_epochs 1 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-5 \
    --beta 0.1 \
    --logging_steps 10 \
    \
    --optim "adamw_8bit" \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.1 \
    --weight_decay 0.1 \
    --max_grad_norm 0.1 \
    --fsdp "full_shard auto_wrap"\
    --fsdp_config ${FSDP_CONFIG_PATH} \
    \
    --use_vllm True \
    --vllm_mode "server" \
    --vllm_gpu_memory_utilization 0.9 \
    --max_prompt_length 1024 \
    --max_completion_length 1024