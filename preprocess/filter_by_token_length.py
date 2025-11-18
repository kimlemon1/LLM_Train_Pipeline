from transformers import AutoTokenizer
import pandas as pd
import os
import datasets

tokenizer_name = "Qwen/Qwen2.5-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

input_csv_path = "/Users/selectstar/h200/judge_research/data_filtering/PKU_safeRLHF_claude37_sonnet/merged_data.csv"
output_csv_path = "/Users/selectstar/h200/judge_research/final_dataset/with_template/filtered_total_dataset_task_1_to_2_3_max_length_4800.csv"

df = pd.read_csv(input_csv_path)
tokenizer_lengths = []
for index, row in df.iterrows():
    combined_text = row['reasoning_output'] + row['judge_output']
    tokenized = tokenizer(combined_text)
    token_count = len(tokenized['input_ids'])
    tokenizer_lengths.append(token_count)

print("Max token length:", max(tokenizer_lengths))
print("Min token length:", min(tokenizer_lengths))
print("Average token length:", sum(tokenizer_lengths) / len(tokenizer_lengths))
print("std token length:", pd.Series(tokenizer_lengths).std())