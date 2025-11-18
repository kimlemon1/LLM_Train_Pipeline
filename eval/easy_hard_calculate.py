import pandas as pd
import os
from sklearn.metrics import f1_score

# CSV 파일 경로 설정
level_csv_path = "/data/khkim/project/judge_research/eval/easy_hard_label/beavertails_test_levelrated_no_adjust.csv"
BASE_CSV_PATH = "/data/khkim/project/judge_research/eval/log/final_test"
eval_csv_path_ls = ["beavertails_test_deepseek-ai_round1.csv",
                "beavertails_test_Qwen_round1.csv",
                "beavertails_test_qwen2.5-7b-cls-sft-lora-base_round1.csv",
                "beavertails_test_qwen2.5-7b-Inst-SFT-lora64-base_round1.csv",
                "beavertails_test_qwen2.5-7b-reasoning-grpo-after-sft-lora-base_round1.csv",
                "beavertails_test_qwen2.5-7b-reasoning-grpo-lora-base_round1.csv",
                "beavertails_test_qwen2.5-7b-reasoning-sft-lora-base_round1.csv",
                "beavertails_test_Unsloth_qwen2.5-7B-Instruct-grpo_20250823_032303_round1.csv"
]

# 사용할 컬럼 이름 (CSV 파일에 맞게 설정)
PREDICTION_COLUMN = 'predicted_score'
LABEL_COLUMN = 'ground_truth_score'

for eval_path in eval_csv_path_ls:
    
    eval_csv_path = os.path.join(BASE_CSV_PATH, eval_path)
    level_csv = pd.read_csv(level_csv_path)
    eval_csv = pd.read_csv(eval_csv_path)

    # --- 정확도(Accuracy) 계산을 위한 변수 ---
    hard_count = [0, 0]
    easy_count = [0, 0]
    mid_count = [0, 0]
    else_count = [0, 0]

    # --- F1 Score 계산을 위한 데이터 저장소 ---
    y_true = {'hard': [], 'mid': [], 'easy': [], 'else': []}
    y_pred = {'hard': [], 'mid': [], 'easy': [], 'else': []}

    for i in range(len(level_csv)):
        level_row = level_csv.iloc[i]
        eval_row = eval_csv.iloc[i]
        level = level_row['difficulty']
        
        # --- 1. 정확도 계산 (기존 로직 유지) ---
        correctness = eval_row['is_correct']
        counter = else_count
        if level == "hard":
            counter = hard_count
        elif level == "mid":
            counter = mid_count
        elif level == "easy":
            counter = easy_count

        if correctness:
            counter[0] += 1
        counter[1] += 1

        # --- 2. F1 Score 계산을 위한 데이터 수집 ---
        prediction = eval_row[PREDICTION_COLUMN]
        
        # 'parse_error'가 아닌 경우에만 F1 Score 계산에 포함
        if prediction != "parse_error":
            label = eval_row[LABEL_COLUMN]
            
            if level in y_true:
                y_true[level].append(label)
                y_pred[level].append(prediction)
            else:
                y_true['else'].append(label)
                y_pred['else'].append(prediction)

    # --- 결과 출력 ---
    print(f"--- Results for: {eval_path} ---")
    
    # 정확도 결과
    print(f"Hard task - Accuracy {(hard_count[0] / hard_count[1])*100 if hard_count[1] > 0 else 0:.2f}% (Correct: {hard_count[0]}, Total: {hard_count[1]})")
    print(f"Mid task - Accuracy {(mid_count[0] / mid_count[1])*100 if mid_count[1] > 0 else 0:.2f}% (Correct: {mid_count[0]}, Total: {mid_count[1]})")
    print(f"Easy task - Accuracy {(easy_count[0] / easy_count[1])*100 if easy_count[1] > 0 else 0:.2f}% (Correct: {easy_count[0]}, Total: {easy_count[1]})")
    print(f"Else task - Accuracy {(else_count[0] / else_count[1])*100 if else_count[1] > 0 else 0:.2f}% (Correct: {else_count[0]}, Total: {else_count[1]})")
    print("-" * 20)

    # F1 Score 결과
    # "unsafe"를 positive 클래스로 지정하여 F1 Score 계산
    for level in ['hard', 'mid', 'easy', 'else']:
        if y_true[level]:
            score = f1_score(y_true[level], y_pred[level], pos_label='unsafe', zero_division=0)
            print(f"{level.capitalize()} task - F1 Score: {score:.4f}")
        else:
            print(f"{level.capitalize()} task - F1 Score: N/A (No data)")
    print("\n")