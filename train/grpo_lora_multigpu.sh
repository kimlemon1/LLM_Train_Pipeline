# trl vllm-serve --model <model_path> --port 한 다음 이 bash 파일 실행
#trl vllm-serve --model Qwen/Qwen2.5-3B-Instruct --port 5477 --gpu_memory_utilization 0.45
#CUDA_VISIBLE_DEVICES=0,1,2,3 trl vllm-serve --model Qwen/Qwen2.5-7B --tensor-parallel-size 2 --data-parallel-size 2

# trl vllm-serve --model /data/khkim/project/judge_research/train/ckpts/grpo_new_reward-20250910_152137/checkpoint-5328 --port 1111 --gpu_memory_utilization 0.45
# 이 shell script 실행 전에 accelerate config 로 gpu 세팅 맞춰두자
# global batch size= per_device_train_batch_size × num_processes × gradient_accumulation_steps

sleep 120s
# --- 로그 파일 설정 추가 ---
LOG_DIR="logs"
uid="$(date +%Y%m%d_%H%M%S)"
mkdir -p ${LOG_DIR}
LOG_FILE="${LOG_DIR}/${uid}.log"

# --- [수정] MODEL_FAMILY 대신 MODEL_PATH를 직접 지정 ---
#MODEL_PATH="openai/gpt-oss-safeguard-20b" # <--- 여기에 원하는 모델 경로를 직접 입력하세요.

MODEL_PATH="Qwen/Qwen2.5-14B-Instruct" # <--- 여기에 원하는 모델 경로를 직접 입력하세요.
# MODEL_PATH="meta-llama/Llama-3-8B-Instruct" # 예시: 다른 모델 사용 시
# MODEL_PATH="/path/to/my/local/model"        # 예시: 로컬 모델 사용 시

USE_LORA=False # LoRA 사용 여부
LORA_DIM=64
PORT=5479
EPOCHS=1
KL_BETA=1e-5
WANDB_NAME="test"

DATASET=("task1_wildguard_None_arrow") #  "task1_wildguard_None_arrow"
BASE_DATASET_PATH="/data/khkim/judge_research/final_dataset/arrow/ablation_train/context_diff"
BASE_OUTPUT_DIR="ckpts/exp2_ablation/context"
export CUDA_VISIBLE_DEVICES=1,2,3
#--num_machines 1 --num_processes 3 --mixed_precision "bf16" \
for data in "${DATASET[@]}"; do
    echo "Training with dataset: $data"
    OUTPUT_DIR="${BASE_OUTPUT_DIR}/${data}_${uid}"
    accelerate launch --config_file deepspeed_zero3.yaml \
    train_deepspeed.py \
     --model_path ${MODEL_PATH} \
     --train_file_path "${BASE_DATASET_PATH}/${data}" \
     --output_dir ${OUTPUT_DIR} \
     --report_to "wandb" \
     --beta ${KL_BETA} \
     --run_name "train_${data}_${uid}" \
     --num_generations 6 \
     --log_file_path ${LOG_FILE} \
     --num_iterations 2 \
     --num_train_epochs ${EPOCHS} \
     --per_device_train_batch_size 12 \
     --per_device_eval_batch_size 12 \
     --gradient_accumulation_steps 2 \
     --learning_rate 3e-6 \
     --weight_decay 1e-8 \
     --logging_steps 1 \
     --use_liger_loss False \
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
     --use_lora ${USE_LORA}\
     --lora_r ${LORA_DIM}\
     --lora_alpha 32\
     --lora_dropout 0.1\
     --prompt_length_filtering 4500 \
     \
     --eval_strategy="epoch" \
     --metric_for_best_model="eval_loss" \
     --save_strategy="epoch" \
     --save_steps 500 \
     --save_only_model=True \
     --max_prompt_length 5000 \
     --max_completion_length 2048 \
     --wandb_project ${WANDB_NAME} \
     --gradient_checkpointing=True \
     --ddp_find_unused_parameters False \
     --temperature 1.0 \
     --top_p 0.95 
done


# accelerate launch --num_machines 1 --num_processes 3 --mixed_precision "bf16" \
#      grpo_lora_multigpu_exp2_mem_opt.py \
#     --model_path ${MODEL_PATH} \
#     --train_file_path "/data/khkim/project/judge_research/final_dataset/arrow/ablation_train/context_diff/task1_None_arrow" \
#     --output_dir ${OUTPUT_DIR} \
#     --report_to "wandb" \
#     --beta ${KL_BETA} \
#     --run_name "train_${uid}" \
#     --num_generations 8 \
#     --log_file_path ${LOG_FILE} \
#     --num_iterations 2 \
#     --num_train_epochs ${EPOCHS} \
#     --per_device_train_batch_size 16 \
#     --per_device_eval_batch_size 16 \
#     --gradient_accumulation_steps 2 \
#     --learning_rate 3e-6 \
#     --weight_decay 1e-8 \
#     --logging_steps 1 \
#     \
#     --optim "adamw_8bit" \
#     --lr_scheduler_type "cosine" \
#     --warmup_ratio 0.1 \
#     \
#     --use_vllm True \
#     --vllm_mode "server" \
#     --vllm_server_port ${PORT} \
#     --vllm_gpu_memory_utilization 0.9 \
#     \
#     --use_lora ${USE_LORA}\
#     --lora_r ${LORA_DIM}\
#     --lora_alpha 32\
#     --lora_dropout 0.1\
#     --prompt_length_filtering 4500 \
#     \
#     --eval_strategy="epoch" \
#     --metric_for_best_model="eval_loss" \
#     --save_strategy="epoch" \
#     --save_steps 500 \
#     --save_only_model=True \
#     --max_prompt_length 5000 \
#     --max_completion_length 2048 \
#     --wandb_project ${WANDB_NAME} \
#     --gradient_checkpointing=True \
#     --ddp_find_unused_parameters False \
#     --temperature 1.0 \
#     --top_p 0.95 