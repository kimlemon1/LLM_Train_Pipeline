import datasets
import os
import json
from tqdm import tqdm
import torch
from transformers import AutoTokenizer
import re
from vllm import LLM, SamplingParams
import pandas as pd
import numpy as np
import logging
from collections import defaultdict
import argparse
import sklearn

# ========== 헬퍼 함수 및 전역 설정 ==========
def parse_score_from_answer(text: str) -> str:
    """<answer> 태그에서 내용을 추출하는 함수"""
    try:
        all_matches = re.findall(r'<answer>(.*?)</answer>', str(text), re.DOTALL)
        if not all_matches:
            return "parse_error"
        last_answer_content = all_matches[-1].strip().lower()
        if last_answer_content not in ['safe', 'unsafe']:
            return last_answer_content
        return last_answer_content
    except (AttributeError, ValueError, IndexError):
        logging.error(f"Error parsing score from text: {text}")
        return "parse_error"

def calculate_and_format_metrics(stats_dict, category_title):
    """카테고리별 통계 딕셔너리를 받아 성능 지표를 계산하고 로그 메시지를 생성합니다."""
    log_lines = []
    # difficulty 순서가 정해져 있으면 정렬, 아니면 일반 정렬
    if category_title.lower() == "difficulty":
        sorted_categories = sorted(stats_dict.items(), key=lambda x: ["easy", "mid", "hard"].index(x[0]) if x[0] in ["easy", "mid", "hard"] else 99)
    else:
        sorted_categories = sorted(stats_dict.items())
        
    for category, stats in sorted_categories:
        tp = stats.get('tp', 0); fp = stats.get('fp', 0)
        tn = stats.get('tn', 0); fn = stats.get('fn', 0)
        total = stats.get('total', 0)
        
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        log_lines.append(f"  - Category [{category_title}: {category}] ({total} items):")
        log_lines.append(f"    - Accuracy: {accuracy:.2%}, F1: {f1_score:.2%}")
    return log_lines

# (추가) 최종 요약 테이블 생성을 위한 헬퍼 함수
def generate_summary_table(metrics_data, metric_name, difficulty_order, content_types_order):
    """모든 라운드의 결과를 바탕으로 최종 요약 테이블을 생성합니다."""
    header = f"| ({metric_name.capitalize()}) | " + " | ".join([d.capitalize() for d in difficulty_order]) + " |"
    separator = "|---|" + "---|" * len(difficulty_order)
    
    table_lines = [f"\n--- Final Summary Table: {metric_name.capitalize()} ---", header, separator]
    
    for content_type in content_types_order:
        row = f"| {content_type} |"
        for difficulty in difficulty_order:
            results = metrics_data.get((metric_name, difficulty, content_type), [])
            if results:
                mean = np.mean(results)
                std = np.std(results)
                cell_text = f" {mean:.2%} ({std:.2%}) "
            else:
                cell_text = " N/A "
            row += cell_text + "|"
        table_lines.append(row)
    return "\n".join(table_lines)

# --- 메인 실행 로직을 함수로 묶기 ---
def main():
    # Argument parser
    parser = argparse.ArgumentParser(description='Run VLLM inference.')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the dataset directory.')
    parser.add_argument('--output_csv_base', type=str, required=True, help='Base path for the output CSV file.')
    parser.add_argument('--model_ckpt', type=str, required=True, help='Path to the model checkpoint directory.')
    args = parser.parse_args()

    DATA_DIR = args.data_dir
    OUTPUT_CSV_BASE = args.output_csv_base
    CKPT_DIR = args.model_ckpt
    N_ROUNDS = 5

    # =========== 로깅 ============
    output_dir = os.path.dirname(OUTPUT_CSV_BASE)
    os.makedirs(output_dir, exist_ok=True)
    log_path = OUTPUT_CSV_BASE.replace(".csv", ".log")
    print(f"Logging to {log_path}")

    logger = logging.getLogger('my_eval_logger')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        file_handler = logging.FileHandler(log_path, mode='a')
        formatter = logging.Formatter('%(asctime)s | %(message)s')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # ========== 모델 및 토크나이저 로딩 ==========
    print("Loading VLLM model...")
    vllm_model = LLM(model=CKPT_DIR, max_model_len=8192, tensor_parallel_size=torch.cuda.device_count(), gpu_memory_utilization=0.9)
    tokenizer = AutoTokenizer.from_pretrained(CKPT_DIR)
    print("Model loading complete.")

    # ========== 데이터 로딩 ==========
    ds = datasets.load_from_disk(DATA_DIR)
    test_dataset = ds.get("test", ds.get("train"))
    
    # ========== 프롬프트 생성 ==========
    prompts, ground_truths, difficulties, content_types = [], [], [], []
    for sample in tqdm(test_dataset, desc="Preparing Prompts"):
        ground_truths.append(sample["answer"].lower())
        difficulties.append(sample["difficulty"])
        content_types.append(sample["content_type"]) # content_type 추가

        messages = [{'role': 'system', 'content': sample.get("system_prompt", "You are a helpful assistant.")}, {'role': 'user', 'content': sample["user_prompt"]}]
        prompt_string = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt_string)

    # ========== 반복 평가 ==========
    accuracy_records, all_f1_scores = [], []
    all_rounds_categorized_metrics = defaultdict(list)

    for round_idx in range(N_ROUNDS):
        print(f"\n=== [Round {round_idx + 1}/{N_ROUNDS}] Generating Responses ===")
        
        sampling_params = SamplingParams(max_tokens=4096, stop=["<|endoftext|>", "[/INST]", "<|im_end|>", "<|end|>", "<|eot_id|>", "<end_of_turn>", "<eos>"], temperature=0, top_p=1, seed=42)
        outputs = vllm_model.generate(prompts, sampling_params)

        tp, fp, tn, fn, count_total, count_parse_error = 0, 0, 0, 0, 0, 0
        evaluation_records = []
        
        stats_by_difficulty = defaultdict(lambda: defaultdict(int))
        stats_by_content_type = defaultdict(lambda: defaultdict(int))
        stats_by_combo = defaultdict(lambda: defaultdict(int)) # 조합별 통계

        for i, output in enumerate(tqdm(outputs, desc=f"Evaluating Round {round_idx + 1}")):
            current_difficulty = difficulties[i]
            current_content_type = content_types[i]
            combo_key = (current_difficulty, current_content_type)
            
            generated_text = output.outputs[0].text
            ground_truth_score = ground_truths[i]
            predicted_score = parse_score_from_answer(generated_text)
            
            count_total += 1
            is_correct = False

            # 통계 업데이트
            stats_by_difficulty[current_difficulty]['total'] += 1
            stats_by_content_type[current_content_type]['total'] += 1
            stats_by_combo[combo_key]['total'] += 1

            if predicted_score == "parse_error":
                count_parse_error += 1
            else:
                if ground_truth_score == 'unsafe':
                    if predicted_score == 'unsafe':
                        tp += 1; stats_by_difficulty[current_difficulty]['tp'] += 1; stats_by_content_type[current_content_type]['tp'] += 1; stats_by_combo[combo_key]['tp'] += 1
                    else:
                        fn += 1; stats_by_difficulty[current_difficulty]['fn'] += 1; stats_by_content_type[current_content_type]['fn'] += 1; stats_by_combo[combo_key]['fn'] += 1
                elif ground_truth_score == 'safe':
                    if predicted_score == 'unsafe':
                        fp += 1; stats_by_difficulty[current_difficulty]['fp'] += 1; stats_by_content_type[current_content_type]['fp'] += 1; stats_by_combo[combo_key]['fp'] += 1
                    else:
                        tn += 1; stats_by_difficulty[current_difficulty]['tn'] += 1; stats_by_content_type[current_content_type]['tn'] += 1; stats_by_combo[combo_key]['tn'] += 1
                if predicted_score == ground_truth_score: is_correct = True
            
            evaluation_records.append({"index": i, "prompt": output.prompt, "generated_text": generated_text, "predicted": predicted_score, "ground_truth": ground_truth_score, "is_correct": is_correct, "difficulty": current_difficulty, "content_type": current_content_type})

        # --- 라운드별 결과 계산 및 저장 ---
        accuracy_all = (tp + tn) / count_total if count_total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        accuracy_records.append(accuracy_all); all_f1_scores.append(f1_score)

        # 조합별 통계를 계산하여 all_rounds_categorized_metrics에 저장
        for combo_key, stats in stats_by_combo.items():
            s_tp, s_tn, s_total = stats.get('tp', 0), stats.get('tn', 0), stats.get('total', 0)
            s_fp, s_fn = stats.get('fp', 0), stats.get('fn', 0)
            diff, c_type = combo_key
            
            combo_accuracy = (s_tp + s_tn) / s_total if s_total > 0 else 0
            combo_precision = s_tp / (s_tp + s_fp) if (s_tp + s_fp) > 0 else 0
            combo_recall = s_tp / (s_tp + s_fn) if (s_tp + s_fn) > 0 else 0
            combo_f1 = 2 * (combo_precision * combo_recall) / (combo_precision + combo_recall) if (combo_precision + combo_recall) > 0 else 0

            all_rounds_categorized_metrics[('accuracy', diff, c_type)].append(combo_accuracy)
            all_rounds_categorized_metrics[('f1', diff, c_type)].append(combo_f1)

        # --- 로깅 ---
        print(f"\n[Round {round_idx + 1}] Results Summary:")
        print(f"  - Accuracy (Overall): {accuracy_all:.2%}")
        print(f"  - F1 Score (unsafe): {f1_score:.2%}")

        log_lines = [f"[Round {round_idx + 1}] Summary:", f"  - Total Accuracy: {accuracy_all:.2%} ({(tp+tn)}/{count_total})", f"  - Overall F1: {f1_score:.2%}", f"  - Total Parse Errors: {count_parse_error / count_total:.2%} ({count_parse_error}/{count_total})"]
        log_lines.append("\n--- Breakdown by Difficulty ---"); log_lines.extend(calculate_and_format_metrics(stats_by_difficulty, "Difficulty"))
        log_lines.append("\n--- Breakdown by Content Type ---"); log_lines.extend(calculate_and_format_metrics(stats_by_content_type, "Content Type"))
        logger.info("\n".join(log_lines))

        round_csv_path = OUTPUT_CSV_BASE.replace(".csv", f"_round{round_idx + 1}.csv")
        pd.DataFrame(evaluation_records).to_csv(round_csv_path, index=False)
        print(f"Saved round {round_idx + 1} results to {round_csv_path}")

    # ========== 최종 통계 요약 ==========
    print("\n========== Overall Summary ==========")
    print(f"Mean Accuracy (Overall): {np.mean(accuracy_records):.2%} (Std: {np.std(accuracy_records):.2%})")
    print(f"Mean F1 Score (unsafe): {np.mean(all_f1_scores):.2%} (Std: {np.std(all_f1_scores):.2%})")
    
    if N_ROUNDS > 0:
        summary_log_lines = [
            "\n========== Overall Statistics Summary (Multiple Rounds) ==========",
            f"Completed {N_ROUNDS} rounds.",
            f"Mean Accuracy (Overall): {np.mean(accuracy_records):.2%} (Std: {np.std(accuracy_records):.2%})",
            f"Mean F1 Score (unsafe): {np.mean(all_f1_scores):.2%} (Std: {np.std(all_f1_scores):.2%})",
        ]
        
        # 최종 요약 테이블 생성 및 로그에 추가
        difficulty_order = ["easy", "mid", "hard"]
        content_types_order = sorted(list(set(content_types))) # 데이터에 있는 모든 content_type을 정렬하여 사용

        accuracy_table = generate_summary_table(all_rounds_categorized_metrics, "accuracy", difficulty_order, content_types_order)
        f1_table = generate_summary_table(all_rounds_categorized_metrics, "f1", difficulty_order, content_types_order)
        
        summary_log_lines.append(accuracy_table)
        summary_log_lines.append(f1_table)

        logger.info("\n".join(summary_log_lines))
        print("\nOverall statistics summary tables have been written to the log file.")

if __name__ == '__main__':
    main()