import pandas as pd
import os
base_dir = "/Users/selectstar/h200/judge_research/final_dataset/with_template_v2"
file_names = ["task_1_single_mixup_3and4_1500_with_template.csv", "task_2_1_paired_mixup_3and4_1500_with_template.csv", "task_2_2_with_template.csv", "task_2_3_with_template.csv","task_3_unsafe_970_with_context_with_template.csv"]

# load csv files
dfs = [pd.read_csv(os.path.join(base_dir, fn), keep_default_na=False) for fn in file_names]

# merge all dataframes
merged_df = pd.concat(dfs, ignore_index=True)
# save to a new csv file
output_path = os.path.join(base_dir, "final_merged_dataset_with_task3.csv")
merged_df.to_csv(output_path, index=False)