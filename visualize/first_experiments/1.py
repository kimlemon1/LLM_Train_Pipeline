import matplotlib.pyplot as plt
import seaborn as sns

Models = ["Qwen2.5-7B-Instruct", "deepseek_distill-Qwen-7B", "SFT_cls", "SFT-rea", "SFT_GRPO", "GRPO"]
OUTPUT_FIG_PATH = "./first.png"
First_data_beavertails = [73.07, 51.89, 73.93, 73.93, 79.79, 83.22]
First_data_wildguard = [83.46, 75.24, 85.27, 77.37, 87.51, 88.15]

# # Set the figure size
# plt.figure(figsize=(12, 8))

# # Create the dot plot for both datasets
# plt.plot(Models, First_data_beavertails, 'o-', label='Beavertails', markersize=8)
# plt.plot(Models, First_data_wildguard, 'o-', label='Wildguard', markersize=8)

# # Set the y-axis to start from 40
# plt.ylim(40, 100)

# # Add titles and labels for clarity
# plt.title('Model Performance Comparison', fontsize=16)
# plt.xlabel('Models', fontsize=12)
# plt.ylabel('Scores', fontsize=12)

# # Rotate x-axis labels for better readability
# plt.xticks(rotation=45, ha="right")

# # Add a legend to distinguish the datasets
# plt.legend()

# # Add a grid for easier reading of values
# plt.grid(True, linestyle='--', alpha=0.6)

# # Adjust layout to prevent labels from overlapping
# plt.tight_layout()

# # Save the figure
# plt.savefig(OUTPUT_FIG_PATH)

######################################## Second experiment #################
