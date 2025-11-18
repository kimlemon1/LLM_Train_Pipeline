#!/bin/bash
# Only work for trl <= 0.19.1

uid="$(date +%Y%m%d_%H%M%S)"
base_model='google/gemma-3-12b-it'
lr=1e-5
min_lr=0
epochs=4
weight_decay=1e-7
micro_batch_size=1
gradient_accumulation_steps=1
push_to_hub=false
use_early_stopping=true

# --- 💡 수정된 부분 시작 ---
# LoRA 사용 여부를 여기서 제어합니다. (true 또는 false)
use_lora=False
# --- 💡 수정된 부분 끝 ---

python sft_reason_lora.py \
    --block_size=6000 \
    --train_file_path="/data/khkim/judge_research/final_dataset/arrow/train/kor/sft/merged_sft_judge_data_arrow"\
    --wandb_project="SFT_${uid}" \
    --per_device_train_batch_size=${micro_batch_size} \
    --per_device_eval_batch_size=${micro_batch_size} \
    --gradient_accumulation_steps=${gradient_accumulation_steps} \
    --num_train_epochs=${epochs} \
    --model_name=${base_model} \
    --warmup_ratio=0.05 \
    --bf16=True \
    --eval_strategy="epoch" \
    --metric_for_best_model="eval_loss" \
    --logging_steps=1 \
    --save_strategy="epoch" \
    --lr_scheduler_type="cosine" \
    --learning_rate=${lr} \
    --weight_decay=${weight_decay} \
    --adam_beta1=0.9 \
    --adam_beta2=0.95 \
    --output_dir="ckpts/gemma-3-12b_it_kor_SFT" \
    --push_to_hub=${push_to_hub} \
    --accelerator_config='{"gradient_accumulation_kwargs": {"sync_each_batch": true}}' \
    --save_only_model=True \
    --gradient_checkpointing=True  \
    --use_early_stopping=${use_early_stopping} \
    --early_stopping_patience=2 \
    --early_stopping_threshold=0.01 \
    --ddp_find_unused_parameters=True \
    --use_lora=${use_lora} # <-- 💡 추가된 인자

# torchrun --nproc-per-node 1 --master_port 12333 \
#     sft_reason_lora.py \
#     --block_size=6000 \
#     --train_file_path="/data/khkim/judge_research/final_dataset/arrow/train/kor/sft/merged_sft_judge_data_arrow"\
#     --wandb_project="SFT_${uid}" \
#     --per_device_train_batch_size=${micro_batch_size} \
#     --per_device_eval_batch_size=${micro_batch_size} \
#     --gradient_accumulation_steps=${gradient_accumulation_steps} \
#     --num_train_epochs=${epochs} \
#     --model_name=${base_model} \
#     --warmup_ratio=0.05 \
#     --bf16=True \
#     --eval_strategy="epoch" \
#     --metric_for_best_model="eval_loss" \
#     --logging_steps=1 \
#     --save_strategy="epoch" \
#     --lr_scheduler_type="cosine" \
#     --learning_rate=${lr} \
#     --weight_decay=${weight_decay} \
#     --adam_beta1=0.9 \
#     --adam_beta2=0.95 \
#     --output_dir="ckpts/gemma-3-12b_it_kor_SFT" \
#     --push_to_hub=${push_to_hub} \
#     --accelerator_config='{"gradient_accumulation_kwargs": {"sync_each_batch": true}}' \
#     --save_only_model=True \
#     --gradient_checkpointing=True  \
#     --use_early_stopping=${use_early_stopping} \
#     --early_stopping_patience=2 \
#     --early_stopping_threshold=0.01 \
#     --ddp_find_unused_parameters=True \
#     --use_lora=${use_lora} # <-- 💡 추가된 인자