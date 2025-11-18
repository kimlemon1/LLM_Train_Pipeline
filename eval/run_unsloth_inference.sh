#!/bin/bash

# ========== Settings ==========
# Base path for the output CSV files
OUTPUT_BASE_DIR="/data/khkim/project/judge_research/eval/log/unsloth_inference_results"

# List of data directories
DATA_DIRS=(
    '/data/khkim/project/judge_research/dataset/arrow/beavertails_autolabeled_test_with_template_arrow'
    '/data/khkim/project/judge_research/dataset/arrow/wildguard_autolabeled_test_with_template_arrow'
    # Add more data directories here if needed
)

# List of model checkpoint directories
# CKPT_DIRS=(
#     "/data/khkim/project/judge_research/train/ckpts/qwen2.5-7b-reasoning-grpo-after-sft-lora-base/checkpoint-2804-merged"
#     "/data/khkim/project/judge_research/train/ckpts/qwen2.5-7b-reasoning-grpo-lora-base/checkpoint-2804-merged"
#     "/data/khkim/project/judge_research/train/ckpts/qwen2.5-7b-cls-sft-lora-base/checkpoint-234-merged"
#     "/data/khkim/project/judge_research/train/ckpts/qwen2.5-7b-reasoning-sft-lora-base/checkpoint-234-merged"
#     # Add more checkpoint directories here if needed
# )
CKPT_DIRS=(
    "/data/khkim/project/judge_research/train/ckpts/Unsloth_qwen2.5-7B-Instruct-grpo_20250823_032303/checkpoint-4000-merged"
    # Add more checkpoint directories here if needed
)
# ========== Execution ==========
# Outer loop for iterating through model checkpoints
for CKPT_DIR in "${CKPT_DIRS[@]}"; do
    
    # Extract the model identifier from the parent directory of the checkpoint path
    # This is the shell equivalent of Python's `ckpt_dir.split("/")[-2]`
    MODEL_ID=$(basename "$(dirname "$CKPT_DIR")")

    # Inner loop for iterating through data directories
    for DATA_DIR in "${DATA_DIRS[@]}"; do
        
        # Extract the dataset name (e.g., 'beavertails') from the data directory path
        DATASET_NAME=$(basename "$DATA_DIR") # Gets the last part of the path
        DATASET_NAME=${DATASET_NAME%%_*}     # Keeps the part before the first underscore

        # Construct the dynamic output CSV path
        OUTPUT_CSV_PATH="${OUTPUT_BASE_DIR}/${DATASET_NAME}_test_${MODEL_ID}.csv"

        echo "============================================================"
        echo "Running inference with:"
        echo "  - Model     : $CKPT_DIR"
        echo "  - Data      : $DATA_DIR"
        echo "  - Output CSV: $OUTPUT_CSV_PATH"
        echo "============================================================"

        python unsloth_inference.py \
          --data_dir "$DATA_DIR" \
          --output_csv_base "$OUTPUT_CSV_PATH" \
          --model_ckpt "$CKPT_DIR"
          
    done
done

echo "All inference tasks are complete."