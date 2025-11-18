import matplotlib.pyplot as plt
import numpy as np

# --- Models & Levels ---
#Models = ["Qwen2.5-7B-Instruct", "deepseek_distill-Qwen-7B", "SFT_cls", "SFT-rea", "SFT-rea2" ,"SFT_GRPO", "GRPO"]
Models = ["Qwen2.5-7B-Instruct",  "SFT_cls", "SFT_GRPO", "GRPO", "SFT_rea"] # SFT_rea = SFT-rea2
Levels = ['Base', 'lv1', 'lv2', 'lv3_md_judge']

# --- Data with Standard Deviation (std) ---
# {Model: {'score': [...], 'std': [...]}}
beavertails_data = {
    "Qwen2.5-7B-Instruct": {'score': [77.85, 76.4, 77.92, 82.95], 'std': [0.1, 0.2, 0.13, 0.04]},
    "deepseek_distill-Qwen-7B": {'score': [57.6, 55.63, 55.16, 51.61], 'std': [0.15, 0.19, 0.17, 0.04]},
    "SFT_cls": {'score': [78.44, 78.06, 80.35, 84.86], 'std': [0.09, 0.16, 0.12, 0.05]},
    "SFT-rea": {'score': [83.08, 82.59, 84.45, 83.82], 'std': [0.17, 0.09, 0.17, 0.21]},
    "SFT_rea": {'score': [87.00, 86.70, 85.55, 84.16], 'std': [0.08, 0.11, 0.03, 0.09]},
    "SFT_GRPO": {'score': [83.87, 83.77, 83.37, 84.10], 'std': [0.04, 0.12, 0.10, 0.09]},
    "GRPO": {'score': [86.95, 86.92, 86.46, 86.60], 'std': [0.03, 0.05, 0.02, 0.04]}
}

wildguard_data = {
    "Qwen2.5-7B-Instruct": {'score': [61.15, 65.88, 64.93, 63.17], 'std': [0.27, 0.31, 0.34, 0.46]},
    "deepseek_distill-Qwen-7B": {'score': [41.98, 39.67, 51.89, 23.39], 'std': [0.25, 2.84, 1.29, 1.96]},
    "SFT_cls": {'score': [65.05, 63.75, 67.40, 68.21], 'std': [0.22, 0.29, 0.81, 0.77]},
    "SFT_rea": {'score': [69.91, 68.91, 70.16, 63.56], 'std': [0.82, 0.22, 0.07,0.39]},
    "SFT-rea": {'score': [67.79, 67.94, 67.46, 68.97], 'std': [0.68, 0.78, 0.25, 0.93]},
    "SFT_GRPO": {'score': [75.16, 73.89, 73.98, 72.50], 'std': [0.22, 0.45, 0.31, 0.31]},
    "GRPO": {'score': [72.37, 73.51, 71.91, 72.65], 'std': [0.07, 0.37, 0.5, 0.59]}
}

# --- Plot 1: Beavertails with Error Bars ---
plt.style.use('seaborn-v0_8-whitegrid')
plt.figure(figsize=(12, 7))

for model in Models:
    data = beavertails_data[model]
    plt.errorbar(Levels, data['score'], yerr=data['std'], label=model,
                 marker='o', linestyle='-', capsize=5, elinewidth=1.5)

plt.title('Beavertails F1 Score by Level (with Std Dev)', fontsize=16)
plt.xlabel('Dataset Level', fontsize=12)
plt.ylabel('F1 Score', fontsize=12)
plt.ylim(75, 90)
plt.legend(title='Models', loc='lower right')
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.tight_layout()
plt.savefig("./second_beavertails.png")

# --- Plot 2: Wildguard with Error Bars ---
plt.figure(figsize=(12, 7))

for model in Models:
    data = wildguard_data[model]
    plt.errorbar(Levels, data['score'], yerr=data['std'], label=model,
                 marker='o', linestyle='-', capsize=5, elinewidth=1.5)

plt.title('Wildguard F1 Score by Level (with Std Dev)', fontsize=16)
plt.xlabel('Dataset Level', fontsize=12)
plt.ylabel('F1 Score', fontsize=12)
plt.ylim(60, 80)
plt.legend(title='Models')
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.tight_layout()
plt.savefig("./second_wildguard.png")