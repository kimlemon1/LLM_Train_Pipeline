# trl vllm-serve --model <model_path> --port 한 다음 이 bash 파일 실행
#trl vllm-serve --model Qwen/Qwen2.5-7B-Instruct --port 5477 --gpu_memory_utilization 0.45
#CUDA_VISIBLE_DEVICES=0,1,2,3 trl vllm-serve --model Qwen/Qwen2.5-7B --tensor-parallel-size 2 --data-parallel-size 2

# trl vllm-serve --model /data/khkim/project/judge_research/train/ckpts/grpo_new_reward-20250910_152137/checkpoint-5328 --port 1111 --gpu_memory_utilization 0.45
# 이 shell script 실행 전에 accelerate config 로 gpu 세팅 맞춰두자

# global batch size= per_device_train_batch_size × num_processes × gradient_accumulation_steps

###########################
# 아래 내용 : 하나의 port로 두개의 vllm 서버 돌리기 시도. 실패함
# python -m vllm.entrypoints.openai.api_server \
#   --model Qwen/Qwen2.5-7B-Instruct \
#   --port 4444 \
#   --data-parallel-rpc-port 8005 \
#   --gpu-memory-utilization 0.45

# trl vllm-serve   \
#      --model Qwen/Qwen2.5-7B-Instruct\
#      --port 5477   --data-parallel-rpc-port 8005\
#      --gpu_memory_utilization 0.45

#vllm serve Qwen/Qwen2.5-7B-Instruct \
#    --port 5477 \
#    --data-parallel-rpc-port 13345
##########################

# --- 로그 파일 설정 추가 ---
LOG_DIR="logs"
uid="$(date +%Y%m%d_%H%M%S)"
mkdir -p ${LOG_DIR}
LOG_FILE="${LOG_DIR}/${uid}.log"

# --- [수정] MODEL_FAMILY 대신 MODEL_PATH를 직접 지정 ---
MODEL_PATH="/data/cykim/elice_backup/rtmcy/DIR/Qwen2.5-7B-Instruct" # <--- 여기에 원하는 모델 경로를 직접 입력하세요.
# MODEL_PATH="meta-llama/Llama-3-8B-Instruct" # 예시: 다른 모델 사용 시
# MODEL_PATH="/path/to/my/local/model"        # 예시: 로컬 모델 사용 시

USE_LORA=False
LORA_DIM=64
OUTPUT_DIR="ckpts/exp2_compare_8/full_aug_task12_temp3_w_no_context-${uid}"
PORT=5478
EPOCHS=5
KL_BETA=1e-5
WANDB_NAME="Exp2_compare_8"

accelerate launch --num_machines 1 --num_processes 1 --mixed_precision "bf16" \
     grpo_lora_multigpu_exp2.py \
    --model_path ${MODEL_PATH} \
    --train_file_path "/data/khkim/project/judge_research/dataset/Second_exp_refined/arrow/train/full_aug/task12/train_full_aug_task12_temp3_w_no_context_arrow" \
    --output_dir ${OUTPUT_DIR} \
    --report_to "wandb" \
    --beta ${KL_BETA} \
    --run_name "train_${uid}" \
    --num_generations 6 \
    --log_file_path ${LOG_FILE} \
    --num_iterations 2 \
    --num_train_epochs ${EPOCHS} \
    --per_device_train_batch_size 6 \
    --per_device_eval_batch_size 6 \
    --gradient_accumulation_steps 2 \
    --learning_rate 3e-6 \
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
    --vllm_gpu_memory_utilization 0.45 \
    \
    --use_lora ${USE_LORA}\
    --lora_r ${LORA_DIM}\
    --lora_alpha 32\
    --lora_dropout 0.1\
    --prompt_length_filtering 4800 \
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