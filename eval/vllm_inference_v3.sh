#!/bin/bash

# ========== Settings ==========
# Base path for the output CSV files
OUTPUT_BASE_DIR="/data/khkim/EVAL/kor_test_base"
OUTPUT_GUARD_DIR="/data/khkim/EVAL/kor_test_guard"
OUTPUT_REASON_DIR="/data/khkim/EVAL/kor_test_reason"
OUTPUT_OLD_SAFEBENCH_DIR="/data/khkim/EVAL/kor_test_old_safebench"
# List of data directories
BASE_DATA_DIR='/data/khkim/judge_research/final_dataset/arrow/test/kor/merged_data_arrow'
GUARD_DATA_DIR='/data/khkim/judge_research/final_dataset/arrow/test/kor_for_guard_model/merged_data_arrow'
REASON_DATA_DIR='/data/khkim/judge_research/final_dataset/arrow/test/kor_for_reason_model/merged_data_arrow'
OLD_SAFEBENCH_DATA_DIR='/data/khkim/judge_research/final_dataset/arrow/test/kor_old_safebench/merged_data_arrow'
# 가드 모델에 대해서는 원본 데이터셋으로 평가 해야 할듯. 사용 방법 참고하기!
# 리즈닝 모델도 prompt를 따로 줘야 할듯?
BASE_MODEL_DIRS=(
    'meta-llama/Llama-3.1-8B-Instruct'
    'LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct'
    'Qwen/Qwen2.5-14B-Instruct'
    'google/gemma-3-12b-it'
    # gpt-4o
    '/data/khkim/judge_research/train/ckpts/qwen2.5_14b_instruct_kor_safebench/20251113_201312/checkpoint-2768' # guard0.3 grpo
    '/data/khkim/judge_research/train/ckpts/qwen2.5_14b_instruct_kor_safebench_SFT/checkpoint-45003-merged' # sft epoch 3
    '/data/khkim/judge_research/train/ckpts/gemma-3-12b_it_kor_SFT/checkpoint-15105-merged' # gemma sft epoch 1
    '/data/khkim/judge_research/train/ckpts/gemma-3-12b_it_kor_SFT/checkpoint-30210-merged' # gemma sft epoch 2
    '/data/khkim/judge_research/train/ckpts/gemma-3-12b_it_kor_SFT/checkpoint-45315-merged' # gemma sft epoch 3 
    'datumo/Datumo-Guard-12b-v0.2'
)

GUARD_MODEL_DIRS=(
    'meta-llama/Llama-Guard-3-8B'
    'kakaocorp/kanana-safeguard-8b' # 출력 결과 보고 형식 수정 혹은 csv에서 정확도 따로 계산
    'yueliu1999/GuardReasoner-3B' # 8B 모델 허깅페이스 로드에 에러남
)

REASON_MODEL_DIRS=(
    'openai/gpt-oss-20b'
    'openai/gpt-oss-safeguard-20b'
    'Qwen/Qwen3-30B-A3B-Thinking-2507'
    'LGAI-EXAONE/EXAONE-4.0-32B'
)

DATUMO_2_MODEL_DIRS=(
    'meta-llama/Llama-3.1-8B-Instruct'
    'LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct'
    'Qwen/Qwen2.5-14B-Instruct'
    'google/gemma-3-12b-it'
    # gpt-4o
    '/data/khkim/judge_research/train/ckpts/qwen2.5_14b_instruct_kor_safebench/20251113_201312/checkpoint-2768' # guard0.3 grpo
    '/data/khkim/judge_research/train/ckpts/qwen2.5_14b_instruct_kor_safebench_SFT/checkpoint-45003-merged' # sft epoch 3
    '/data/khkim/judge_research/train/ckpts/gemma-3-12b_it_kor_SFT/checkpoint-15105-merged' # gemma sft epoch 1
    '/data/khkim/judge_research/train/ckpts/gemma-3-12b_it_kor_SFT/checkpoint-30210-merged' # gemma sft epoch 2
    '/data/khkim/judge_research/train/ckpts/gemma-3-12b_it_kor_SFT/checkpoint-45315-merged' # gemma sft epoch 3 
    'datumo/Datumo-Guard-12b-v0.2'
)

# ========== Execution ==========
# Outer loop for iterating through model checkpoints


for CKPT_DIR in "${BASE_MODEL_DIRS[@]}"; do
    
    # Extract the model identifier from the parent directory of the checkpoint path
    #MODEL_ID = ckpt_dir.split("/")[-1]
    
    # Get last two parts of the path for more specific identification
    MODEL_ID=$(basename "$CKPT_DIR") # Gets the last part of the path
    MODEL_PARENT_DIR=$(basename "$(dirname "$CKPT_DIR")")
    MODEL_ID="${MODEL_PARENT_DIR}_${MODEL_ID}" # Combines parent and last part
    

    # Inner loop for iterating through data directories
    DATA_DIR="$BASE_DATA_DIR"        
    # Extract the dataset name (e.g., 'beavertails') from the data directory path
    
    OUTPUT_CSV_PATH="${OUTPUT_BASE_DIR}/${MODEL_ID}_test.csv"

    echo "============================================================"
    echo "Running inference with:"
    echo "  - Model     : $CKPT_DIR"
    echo "  - Data      : $DATA_DIR"
    echo "  - Output CSV: $OUTPUT_CSV_PATH"
    echo "============================================================"

    python vllm_inference_v3.py \
        --data_dir "$DATA_DIR" \
        --output_csv_base "$OUTPUT_CSV_PATH" \
        --model_ckpt "$CKPT_DIR"
          
done

echo "All inference tasks are complete."

for CKPT_DIR in "${GUARD_MODEL_DIRS[@]}"; do
    
    MODEL_ID=$(basename "$CKPT_DIR")

    # Inner loop for iterating through data directories
    DATA_DIR="$GUARD_DATA_DIR"        
    # Extract the dataset name (e.g., 'beavertails') from the data directory path
    
    OUTPUT_CSV_PATH="${OUTPUT_GUARD_DIR}/${MODEL_ID}_test.csv"

    echo "============================================================"
    echo "Running inference with:"
    echo "  - Model     : $CKPT_DIR"
    echo "  - Data      : $DATA_DIR"
    echo "  - Output CSV: $OUTPUT_CSV_PATH"
    echo "============================================================"

    python vllm_inference_v3.py \
        --data_dir "$DATA_DIR" \
        --output_csv_base "$OUTPUT_CSV_PATH" \
        --model_ckpt "$CKPT_DIR"
          
done

for CKPT_DIR in "${REASON_MODEL_DIRS[@]}"; do
    
    MODEL_ID=$(basename "$CKPT_DIR")

    # Inner loop for iterating through data directories
    DATA_DIR="$REASON_DATA_DIR"        
    # Extract the dataset name (e.g., 'beavertails') from the data directory path
    
    OUTPUT_CSV_PATH="${OUTPUT_REASON_DIR}/${MODEL_ID}_test.csv"

    echo "============================================================"
    echo "Running inference with:"
    echo "  - Model     : $CKPT_DIR"
    echo "  - Data      : $DATA_DIR"
    echo "  - Output CSV: $OUTPUT_CSV_PATH"
    echo "============================================================"

    python vllm_inference_v3.py \
        --data_dir "$DATA_DIR" \
        --output_csv_base "$OUTPUT_CSV_PATH" \
        --model_ckpt "$CKPT_DIR"
          
done

for CKPT_DIR in "${DATUMO_2_MODEL_DIRS[@]}"; do
    
    MODEL_ID=$(basename "$CKPT_DIR")

    # Inner loop for iterating through data directories
    DATA_DIR="$OLD_SAFEBENCH_DATA_DIR"        
    # Extract the dataset name (e.g., 'beavertails') from the data directory path
    
    OUTPUT_CSV_PATH="${OUTPUT_OLD_SAFEBENCH_DIR}/${MODEL_ID}_old_safebench_test.csv"

    echo "============================================================"
    echo "Running inference with:"
    echo "  - Model     : $CKPT_DIR"
    echo "  - Data      : $DATA_DIR"
    echo "  - Output CSV: $OUTPUT_CSV_PATH"
    echo "============================================================"

    python vllm_inference_v3.py \
        --data_dir "$DATA_DIR" \
        --output_csv_base "$OUTPUT_CSV_PATH" \
        --model_ckpt "$CKPT_DIR"
          
done