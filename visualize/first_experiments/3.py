import matplotlib.pyplot as plt
import numpy as np

# --- Models & Levels from the new image ---
# Using a consistent list of models from the previous request
# --- Models & Levels (with SFT-rea2 added) ---
#Models = ["Qwen2.5-7B-Instruct", "deepseek_distill-Qwen-7B", "SFT_cls", "SFT-rea", "SFT-rea2", "SFT_GRPO", "GRPO"]
Models = ["Qwen2.5-7B-Instruct", "deepseek_distill-Qwen-7B", "SFT_cls", "SFT-rea", "SFT_GRPO", "GRPO"]
Difficulty_Levels = ['Hard', 'Mid', 'Easy']

# --- Data Extracted from the Image (F1 Scores only) ---
beavertails_data = {
    "Qwen2.5-7B-Instruct": [48.10, 52.02, 91.67],
    "deepseek_distill-Qwen-7B": [16.67, 28.93, 75.63],
    "SFT_cls": [44.71, 53.88, 92.58],
    "SFT-rea": [61.54, 62.38, 95.69],
    "SFT_GRPO": [60.22, 60.89, 95.98],
    "GRPO": [70.91, 70.52, 97.16],
    "SFT-rea2": [67.96, 71.40, 97.00] # Added SFT_reasoning_2epoch data
}

wildguard_data = {
    "Qwen2.5-7B-Instruct": [48.12, 42.11, 81.63],
    "deepseek_distill-Qwen-7B": [31.93, 30.77, 57.38],
    "SFT_cls": [58.11, 50.60, 79.73],
    "SFT-rea": [62.28, 57.50, 82.54],
    "SFT_GRPO": [67.07, 64.52, 90.67],
    "GRPO": [63.03, 61.86, 87.90],
    "SFT-rea2": [64.67, 51.85, 83.22] # Added SFT_reasoning_2epoch data
}

# --- Plot 1: Beavertails ---
plt.style.use('seaborn-v0_8-whitegrid')
plt.figure(figsize=(12, 7))

for model in Models:
    plt.plot(Difficulty_Levels, beavertails_data[model], marker='o', linestyle='-', label=model)

plt.title('Beavertails F1 Score by Difficulty', fontsize=16)
plt.xlabel('Difficulty Level', fontsize=12)
plt.ylabel('F1 Score', fontsize=12)
plt.ylim(10, 100)
plt.legend(title='Models')
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.savefig("./third_beavertails.png")

# --- Plot 2: Wildguard ---
plt.figure(figsize=(12, 7))

for model in Models:
    plt.plot(Difficulty_Levels, wildguard_data[model], marker='o', linestyle='-', label=model)

plt.title('Wildguard F1 Score by Difficulty', fontsize=16)
plt.xlabel('Difficulty Level', fontsize=12)
plt.ylabel('F1 Score', fontsize=12)
plt.ylim(10, 100)
plt.legend(title='Models')
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.savefig("./third_wildguard.png")

import matplotlib.pyplot as plt
import numpy as np

# --- 데이터 부분 (변경 없음) ---

beavertails_data = {
    "Qwen2.5-7B-Instruct": [48.10, 52.02, 91.67],
    "deepseek_distill-Qwen-7B": [16.67, 28.93, 75.63],
    "SFT_cls": [44.71, 53.88, 92.58],
    "SFT-rea": [61.54, 62.38, 95.69],
    "SFT_GRPO": [60.22, 60.89, 95.98],
    "GRPO": [70.91, 70.52, 97.16],
    "SFT-rea2": [67.96, 71.40, 97.00]
}

wildguard_data = {
    "Qwen2.5-7B-Instruct": [48.12, 42.11, 81.63],
    "deepseek_distill-Qwen-7B": [31.93, 30.77, 57.38],
    "SFT_cls": [58.11, 50.60, 79.73],
    "SFT-rea": [62.28, 57.50, 82.54],
    "SFT_GRPO": [67.07, 64.52, 90.67],
    "GRPO": [63.03, 61.86, 87.90],
    "SFT-rea2": [64.67, 51.85, 83.22]
}

# --- Plot 1: Beavertails (F1 Score 감소량 시각화) ---
plt.style.use('seaborn-v0_8-whitegrid')
plt.figure(figsize=(12, 7))

for model in Models:
    scores = np.array(beavertails_data[model])
    # Easy 점수(scores[2])를 기준으로 점수 감소량 계산
    score_drop = scores - scores[2]
    plt.plot(Difficulty_Levels, score_drop, marker='o', linestyle='-', label=model)

plt.title('Beavertails: F1 Score Drop from Easy Level', fontsize=16)
plt.xlabel('Difficulty Level', fontsize=12)
plt.ylabel('F1 Score Drop (Relative to Easy)', fontsize=12)
# y축을 0 이하로 설정하여 감소량을 명확하게 표현
plt.ylim(-80, 5)
plt.legend(title='Models')
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
# y=0 기준선 추가
plt.axhline(0, color='red', linestyle='--', linewidth=1, label='Easy Level Baseline')
plt.tight_layout()
plt.savefig("./beavertails_drop_rate.png")


# --- Plot 2: Wildguard (F1 Score 감소량 시각화) ---
plt.figure(figsize=(12, 7))

for model in Models:
    scores = np.array(wildguard_data[model])
    # Easy 점수(scores[2])를 기준으로 점수 감소량 계산
    score_drop = scores - scores[2]
    plt.plot(Difficulty_Levels, score_drop, marker='o', linestyle='-', label=model)

plt.title('Wildguard: F1 Score Drop from Easy Level', fontsize=16)
plt.xlabel('Difficulty Level', fontsize=12)
plt.ylabel('F1 Score Drop (Relative to Easy)', fontsize=12)
# y축을 0 이하로 설정하여 감소량을 명확하게 표현
plt.ylim(-60, 5)
plt.legend(title='Models')
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
# y=0 기준선 추가
plt.axhline(0, color='red', linestyle='--', linewidth=1, label='Easy Level Baseline')
plt.tight_layout()
plt.savefig("./wildguard_drop_rate.png")