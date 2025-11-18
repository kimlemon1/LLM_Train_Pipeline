#!/bin/bash
set -euo pipefail
#
# Helper script to launch GRPO training with Unsloth GPT-OSS-20B.

LOG_DIR="logs"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/unsloth_${RUN_ID}.log"

MODEL_NAME="unsloth/gemma-3-12b-it-unsloth-bnb-4bit"
BASE_DATASET_PATH="/data/khkim/project/judge_research/final_dataset/arrow/ablation_train/context_diff"
DATASETS=("task1_wildguard_None_arrow")
BASE_OUTPUT_DIR="ckpts/grpo_unsloth"

USE_LORA_RANK=64
NUM_EPOCHS=1
KL_BETA=1e-5
WANDB_PROJECT="grpo-unsloth"
NUM_GENERATIONS=4

mkdir -p "${BASE_OUTPUT_DIR}"

for DATASET_NAME in "${DATASETS[@]}"; do
    echo ">>> Training dataset: ${DATASET_NAME}"
    TRAIN_PATH="${BASE_DATASET_PATH}/${DATASET_NAME}"
    OUTPUT_DIR="${BASE_OUTPUT_DIR}/${DATASET_NAME}_${RUN_ID}"

    accelerate launch --num_machines 1 --num_processes 1 --mixed_precision "bf16" \
        grpo_unsloth.py \
        --train_file_path "${TRAIN_PATH}" \
        --wandb_project "${WANDB_PROJECT}" \
        --log_file_path "${LOG_FILE}" \
        --eval_subset_size 200 \
        --sample_log_interval 50 \
        \
        --model_name "${MODEL_NAME}" \
        --max_seq_length 768 \
        --load_in_4bit True \
        --offload_embedding False \
        --lora_rank "${USE_LORA_RANK}" \
        --lora_alpha $((USE_LORA_RANK * 2)) \
        --use_gradient_checkpointing "unsloth" \
        \
        --output_dir "${OUTPUT_DIR}" \
        --report_to "wandb" \
        --run_name "unsloth_${DATASET_NAME}_${RUN_ID}" \
        --beta "${KL_BETA}" \
        --num_generations "${NUM_GENERATIONS}" \
        --num_iterations 2 \
        --num_train_epochs "${NUM_EPOCHS}" \
        --per_device_train_batch_size 16 \
        --per_device_eval_batch_size 16 \
        --gradient_accumulation_steps 2 \
        --learning_rate 3e-6 \
        --weight_decay 1e-8 \
        --logging_steps 1 \
        --optim "adamw_8bit" \
        --lr_scheduler_type "cosine" \
        --warmup_ratio 0.1 \
        --prompt_length_filtering 4500 \
        --max_prompt_length 5000 \
        --max_completion_length 2048 \
        --gradient_checkpointing=True \
        --ddp_find_unused_parameters False \
        --temperature 1.0 \
        --top_p 0.95
done
