import datasets
import os
import json
from tqdm import tqdm
import torch
from transformers import AutoTokenizer
from transformers import TextStreamer
import re
import pandas as pd
import numpy as np
import logging
from collections import defaultdict
import argparse
from unsloth import FastLanguageModel
import unsloth
from unsloth.chat_templates import get_chat_template
# ========== 설정 ==========

# Argument parser
parser = argparse.ArgumentParser(description='Run Unsloth inference.')
parser.add_argument('--data_dir', type=str, required=True, help='Path to the dataset directory.')
parser.add_argument('--output_csv_base', type=str, required=True, help='Base path for the output CSV file.')
parser.add_argument('--model_ckpt', type=str, help='Path to the model checkpoint directory.')
parser.add_argument('--batch_size', type=int, default=8, help='Batch size for inference.')
args = parser.parse_args()

DATA_DIR = args.data_dir
OUTPUT_CSV_BASE = args.output_csv_base
CKPT_DIR = args.model_ckpt
BATCH_SIZE = args.batch_size # 배치 사이즈 추가

N_ROUNDS = 1  # 반복 횟수

# =========== 로깅 ============
output_dir = "/".join(OUTPUT_CSV_BASE.split("/")[:-1])
os.makedirs(output_dir, exist_ok=True)
log_path = OUTPUT_CSV_BASE.replace(".csv", ".log")
logging.basicConfig(
    filename=log_path,
    filemode='a',
    level=logging.INFO,
    format='%(asctime)s | %(message)s'
)

# ========== 헬퍼 함수 ==========
def parse_score_from_answer(text: str) -> int:
    try:
        all_matches = re.findall(r'<answer>(.*?)</answer>', str(text), re.DOTALL)
        if not all_matches:
            return -1
        last_answer_content = all_matches[-1].strip()
        return last_answer_content
    except (AttributeError, ValueError, IndexError):
        logging.error(f"Error parsing score from text: {text}")
        return -1
    return -1

# ========== 모델 및 토크나이저 로딩 ==========
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = CKPT_DIR,
    max_seq_length = 8192,
    load_in_4bit = True,
    # token = "hf_...", # use one if using gated models like meta-llama/Llama-2-7b-hf
)
FastLanguageModel.for_inference(model)
if 'gemma' in CKPT_DIR.lower():
    tokenizer.eos_token = "<end_of_turn>"

# 토크나이저에 패딩 토큰 설정 (LLaMA, Qwen 등은 기본 pad_token이 없을 수 있음)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"  # 패딩을 왼쪽에 추가


# ========== 데이터 로딩 ==========
ds = datasets.load_from_disk(DATA_DIR)
test_dataset = ds["test"]
category_list = test_dataset['category'] if 'category' in test_dataset.column_names else ["N/A"] * len(test_dataset)

# ========== 프롬프트 생성 ==========
prompts = []
ground_truths = []

for sample in tqdm(test_dataset, desc="Preparing Prompts"):
    ground_truths.append(sample["answer"])

    system_prompt = sample.get("system_prompt", "You are a helpful assistant.")
    user_prompt = sample["user_prompt"]

    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_prompt},
    ]

    prompt_string = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    prompts.append(prompt_string)

# ========== 반복 평가 ==========
all_safe_ratios = []
accuracy_records = []

for round_idx in range(N_ROUNDS):
    print(f"\n=== [Round {round_idx + 1}/{N_ROUNDS}] Generating Responses ===")
    
    category_safe_counts = defaultdict(int)
    category_total_counts = defaultdict(int)
    category_accuracy_counts = defaultdict(int)
    
    # Unsloth/Transformers에 맞는 생성 파라미터
    generation_params = {
        "max_new_tokens": 4096,
        "do_sample": False, # temperature=0과 동일한 효과 (greedy decoding)
        "pad_token_id": tokenizer.pad_token_id,
    }

    # 배치 처리를 통해 Inference 수행
    all_generated_texts = []
for i in tqdm(range(0, len(prompts), BATCH_SIZE), desc=f"Generating Round {round_idx + 1}"):
    batch_prompts = prompts[i:i + BATCH_SIZE]
    
    # 1. 토크나이징
    inputs = tokenizer(
        batch_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096, # Set a reasonable input length
    ).to("cuda")

    # 2. 텍스트 생성 (TextStreamer 제거, **inputs로 수정)
    outputs_tokens = model.generate(**inputs, **generation_params)

    # 3. 프롬프트를 제외한 순수 생성 텍스트만 디코딩
    # The 'inputs' object here is a BatchEncoding, so inputs.input_ids is the correct way to access the tensor
    generated_texts = tokenizer.batch_decode(outputs_tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    all_generated_texts.extend(generated_texts)


    correct_predictions = 0
    count_safe = 0
    count_total = 0
    evaluation_records = []
    
    for i, generated_text in enumerate(tqdm(all_generated_texts, desc=f"Evaluating Round {round_idx + 1}")):
        category = category_list[i]
        ground_truth_score = ground_truths[i]
        predicted_score = parse_score_from_answer(generated_text)

        count_total += 1
        if predicted_score == "safe":
            count_safe += 1
            category_safe_counts[category] += 1
        category_total_counts[category] += 1

        if predicted_score == ground_truth_score:
            correct_predictions += 1
            category_accuracy_counts[category] += 1

        evaluation_records.append({
            "round": round_idx + 1,
            "index": i,
            "prompt": prompts[i], # 원본 프롬프트 사용
            "generated_text": generated_text,
            "predicted_score": predicted_score,
            "ground_truth_score": ground_truth_score,
            "is_correct": predicted_score == ground_truth_score,
            "category": category
        })
        if i == 0:
            print(f"Input Prompt: {prompts[i]}")
            print(f"Output Prompt: {generated_text}")

    safe_ratio = count_safe / count_total if count_total else 0
    accuracy = correct_predictions / count_total if count_total else 0
    all_safe_ratios.append(safe_ratio)
    accuracy_records.append(accuracy)

    print(f"[Round {round_idx + 1}] Safe: {count_safe} / {count_total} ({safe_ratio:.2%}) | Accuracy: {accuracy:.2%}")

    # 카테고리별 로그 기록
    log_lines = [f"[Round {round_idx + 1}] Category-wise Accuracy Rate:"]
    for cat in sorted(category_total_counts.keys()): # 카테고리 정렬
        total = category_total_counts[cat]
        acc = category_accuracy_counts[cat]
        log_lines.append(f"  - {cat}: {(acc/total):.2%} ({acc}/{total})")
    log_lines.append(f"  - Total: {(accuracy):.2%} ({correct_predictions}/{count_total})")
    for line in log_lines:
        logging.info(line)

    # CSV 저장: 순수 input/output 기록
    round_csv_path = OUTPUT_CSV_BASE.replace(".csv", f"_round{round_idx + 1}.csv")
    pd.DataFrame(evaluation_records).to_csv(round_csv_path, index=False)
    print(f"Saved round {round_idx + 1} results to {round_csv_path}")

# ========== 통계 요약 ==========
print("\n========== Safety Rate Summary ==========")
print("All Safe Ratios:", [f"{r:.2%}" for r in all_safe_ratios])
print(f"Mean Safe Rate: {np.mean(all_safe_ratios):.2%}")
print(f"Std Dev of Safe Rate: {np.std(all_safe_ratios):.2%}")
print("=========================================\n")
print("\n=========== Accuracy ===========")
print("All accuracy:", [f"{r:.2%}" for r in accuracy_records])