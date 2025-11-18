#!/bin/bash

# ========== Settings ==========
# Base path for the output CSV files
OUTPUT_BASE_DIR="/data/khkim/project/judge_research/eval/log/second_final_experiment/datumo_test"

# List of data directories
DATA_DIRS=(
    '/data/khkim/project/judge_research/dataset/arrow/wildguard_autolabeled_test_with_template_arrow'
    # Add more data directories here if needed
)

# List of model checkpoint directories
CKPT_DIRS=(
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3_20250919_172113/checkpoint-892" # semi_task123_3context epoch 1
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3_20250919_172113/checkpoint-1784" # epoch 2
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3_20250919_172113/checkpoint-2676" # epoch 3
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3_20250919_172113/checkpoint-3568" # epoch 4
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3_20250919_172113/checkpoint-4460" # epoch 5
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task12_temp3-20250915_153602/checkpoint-1046" # full_task12_3context epoch 1
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task12_temp3-20250915_153602/checkpoint-2092" # epoch 2
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task12_temp3-20250915_153602/checkpoint-3138" # epoch 3
    #"/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task12_temp3-w_no_context_20250916_172246/checkpoint-2118" # full_task12_4context epoch 1
    #"/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task12_temp3-w_no_context_20250916_172246/checkpoint-4236" # epoch 2
    #"/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task12_temp3-w_no_context_20250916_172246/checkpoint-6354" # epoch 3
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task123_temp3_20250918_221035/checkpoint-1720" # full_task123_3context epoch 1
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task123_temp3_20250918_221035/checkpoint-3440" # epoch 2
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task123_temp3_20250918_221035/checkpoint-5160" # epoch 3
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task123_temp3-w_no_context_20250918_004949/checkpoint-2598" # full_task123_4context epoch 1
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task123_temp3-w_no_context_20250918_004949/checkpoint-5196" # epoch 2
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task123_temp3-w_no_context_20250918_004949/checkpoint-7794" # epoch 3
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3-w_no_context_20250920_171735/checkpoint-888" # semi_task123_4context epoch 1
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3-w_no_context_20250920_171735/checkpoint-1776" # epoch 2
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3-w_no_context_20250920_171735/checkpoint-2664" # epoch 3
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3-w_no_context_20250920_171735/checkpoint-3552" # epoch 4
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3-w_no_context_20250920_171735/checkpoint-4440" # epoch 5
    "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-20250921_234812/checkpoint-300" # task 1 sft
    #"/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-20250918_175333/checkpoint-1170" # autolabeled sft
    #"Qwen/Qwen2.5-3B-Instruct" # base model
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250922_235010/checkpoint-75"
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250922_235010/checkpoint-150"
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250922_235010/checkpoint-225"
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250922_235010/checkpoint-300"
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250922_235010/checkpoint-375"
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250922_235010/checkpoint-450"
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250922_235010/checkpoint-525"
    # Add more checkpoint directories here if needed 위에서부터 순서대로 task 1, 2만/ task 1,2,3 / task 1,2,3 with None content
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

        python vllm_inference.py \
          --data_dir "$DATA_DIR" \
          --output_csv_base "$OUTPUT_CSV_PATH" \
          --model_ckpt "$CKPT_DIR"
          
    done
done

echo "All inference tasks are complete."