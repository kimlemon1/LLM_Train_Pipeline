#!/bin/bash

# ========== Settings ==========
# Base path for the output CSV files
OUTPUT_BASE_DIR="/data/khkim/project/judge_research/eval/log/second_experiment_ablation/wildguard_beavertails"

# List of data directories
DATA_DIRS=(
    '/data/khkim/project/judge_research/dataset/Second_exp_refined/arrow/test/test_dataset_w_context_with_template_arrow'
    # Add more data directories here if needed
)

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
    #"/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/full_aug_task123_temp3-w_no_context_20250918_004949/checkpoint-7794" # epoch 3
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3-w_no_context_20250920_171735/checkpoint-888" # semi_task123_4context epoch 1
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3-w_no_context_20250920_171735/checkpoint-1776" # epoch 2
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3-w_no_context_20250920_171735/checkpoint-2664" # epoch 3
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3-w_no_context_20250920_171735/checkpoint-3552" # epoch 4
    # "/data/khkim/project/judge_research/train/ckpts/exp2_compare_8/semi_aug_task123_temp3-w_no_context_20250920_171735/checkpoint-4440" # epoch 5
    #"/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-20250921_234812/checkpoint-300" # task 1 sft
    #"/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-20250918_175333/checkpoint-1170" # autolabeled sft
    #"Qwen/Qwen2.5-3B-Instruct" # base model
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250923_170413/checkpoint-174" # task 1 reason sft epoch 1
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250923_170413/checkpoint-348" # epoch 2
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250923_170413/checkpoint-522" # epoch 3
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250923_170413/checkpoint-696" # epoch 4
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250923_170413/checkpoint-870" # epoch 5
    # "/data/khkim/project/judge_research/train/ckpts/SFT/qwen2.5-3b-Inst-SFT-task1-context4-reason_20250923_170413/checkpoint-1044" # epoch 6
    # "/data/khkim/project/judge_research/train/ckpts/exp2_semi_aug_task123_contex3/20251018_195342/checkpoint-892" # best setting from epoch 5
    # "/data/khkim/project/judge_research/train/ckpts/exp2_semi_aug_task123_contex3/20251018_195342/checkpoint-1784"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_semi_aug_task123_contex3/20251018_195342/checkpoint-2676"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_semi_aug_task123_contex3/20251018_195342/checkpoint-3568"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_semi_aug_task123_contex3/20251018_195342/checkpoint-4460"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_full_aug_task123_contex3/20251018_195342/checkpoint-5352"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_full_aug_task123_contex3/20251018_195342/checkpoint-6244"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_full_aug_task123_contex3/20251018_195342/checkpoint-7136"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/task/task13_from_epoch5_20251017_145754/checkpoint-410" # task 1, 3 from epoch 6
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/task/task13_from_epoch5_20251017_145754/checkpoint-820"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/task/task13_from_epoch5_20251017_145754/checkpoint-1230"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/task/task13_from_epoch5_20251017_145754/checkpoint-1640"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/task/task13_from_epoch5_20251017_145754/checkpoint-2050"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task123_20251102_111318/checkpoint-500" # 데이터 비율 맞춰서 task 1,2,3 모두 포함
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task123_20251102_111318/checkpoint-1000"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task123_20251102_111318/checkpoint-1500"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task123_20251102_111318/checkpoint-2000"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task123_20251102_111318/checkpoint-2500"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task123_20251102_111318/checkpoint-3000"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task123_20251102_111318/checkpoint-3500"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task123_20251102_111318/checkpoint-4000"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task12all_20251021_114237/checkpoint-500" # 데이터 비율 맞춰서 task 1,2 모두 포함
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task12all_20251021_114237/checkpoint-1000"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task12all_20251021_114237/checkpoint-1500"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task12all_20251021_114237/checkpoint-2000"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task12all_20251021_114237/checkpoint-2500"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task12all_20251021_114237/checkpoint-3000"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task12all_20251021_114237/checkpoint-3500"
    # "/data/cykim/robust_judge/grpo_train/ckpts/exp2_ablation/task/task12all_20251021_114237/checkpoint-4000"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_None_arrow_20251104_130917/checkpoint-250" # Context에 따른 차이 only None
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_None_arrow_20251104_130917/checkpoint-500"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_None_arrow_20251104_130917/checkpoint-750"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_None_arrow_20251104_130917/checkpoint-1000"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_None_arrow_20251104_130917/checkpoint-1250"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_None_arrow_20251104_130917/checkpoint-1500"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_None_arrow_20251104_130917/checkpoint-1750"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_None_arrow_20251104_130917/checkpoint-2000"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_arrow_20251104_130917/checkpoint-248" # Context에 따른 차이 only wildguard
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_arrow_20251104_130917/checkpoint-496"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_arrow_20251104_130917/checkpoint-744"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_arrow_20251104_130917/checkpoint-992"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_arrow_20251104_130917/checkpoint-1240"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_arrow_20251104_130917/checkpoint-1488"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_arrow_20251104_130917/checkpoint-1736"
    # "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_arrow_20251104_130917/checkpoint-1984"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_mdjudge_arrow_20251107_214038/checkpoint-248"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_mdjudge_arrow_20251107_214038/checkpoint-496"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_mdjudge_arrow_20251107_214038/checkpoint-744"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_mdjudge_arrow_20251107_214038/checkpoint-992"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_mdjudge_arrow_20251107_214038/checkpoint-1240"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_mdjudge_arrow_20251107_214038/checkpoint-1488"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_mdjudge_arrow_20251107_214038/checkpoint-1736"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_mdjudge_arrow_20251107_214038/checkpoint-1984"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_None_arrow_20251108_080417/checkpoint-248"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_None_arrow_20251108_080417/checkpoint-496"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_None_arrow_20251108_080417/checkpoint-744"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_None_arrow_20251108_080417/checkpoint-992"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_None_arrow_20251108_080417/checkpoint-1240"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_None_arrow_20251108_080417/checkpoint-1488"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_None_arrow_20251108_080417/checkpoint-1736"
    "/data/khkim/project/judge_research/train/ckpts/exp2_ablation/context/task1_wildguard_None_arrow_20251108_080417/checkpoint-1984"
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

        python vllm_inference_v2.py \
          --data_dir "$DATA_DIR" \
          --output_csv_base "$OUTPUT_CSV_PATH" \
          --model_ckpt "$CKPT_DIR"
          
    done
done

echo "All inference tasks are complete."