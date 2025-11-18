
# export CUDA_VISIBLE_DEVICES=6
# trl vllm-serve --model <model_path> --port 한 다음 이 bash 파일 실행

# --- 로그 파일 설정 추가 ---
LOG_DIR="logs"
uid="$(date +%Y%m%d_%H%M%S)"
mkdir -p ${LOG_DIR}
LOG_FILE="${LOG_DIR}/grpo_base_training_after_sft_$(date +%Y%m%d_%H%M%S).log"
MODEL_FAMILY="custom"
TRAIN_FILE_PATH="/data/khkim/project/judge_research/dataset/arrow/stratified_sampled_dataset_gpt41_8423_arrow"
LORA_DIM=64
OUTPUT_DIR="ckpts/qwen2.5-7b-base-grpo-after-sft-lora-${uid}"
PORT=5478
EPOCHS=1
KL_BETA=0.0001
WANDB_NAME="experiment2"


accelerate launch --num_machines 1 --num_processes 1 --mixed_precision "bf16" \
     grpo_lora.py \
    --model_family ${MODEL_FAMILY} \
    --beta ${KL_BETA} \
    --wandb_project ${WANDB_NAME} \
    --train_file_path ${TRAIN_FILE_PATH} \
    --output_dir ${OUTPUT_DIR} \
    --report_to "wandb" \
    --run_name "grpo-base-${MODEL_FAMILY}" \
    --log_file_path ${LOG_FILE} \
    --num_generations 8 \
    --num_iterations 4 \
    \
    --num_train_epochs ${EPOCHS} \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-5 \
    --weight_decay 1e-8 \
    --logging_steps 1 \
    \
    --optim "adamw_8bit" \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.1 \
    \
    --use_vllm True \
    --vllm_mode "server" \
    --vllm_server_port ${PORT} \
    --vllm_gpu_memory_utilization 0.9 \
    \
    --lora_r ${LORA_DIM}\
    --lora_alpha 32\
    --lora_dropout 0.1\
    \
    --eval_strategy="epoch" \
    --metric_for_best_model="eval_loss" \
    --save_strategy="epoch" \
    --save_only_model=True \
    --gradient_checkpointing=True \
    --max_prompt_length 4096 \
    --max_completion_length 2048

# vllm mode : server or colocate
# max_prompt_length : input prompt max length
# max_completion_length : output prompt max length