import asyncio
import os
import argparse
import json
import logging

from template.rubric_base_kor import Test_rubric, Wildguard_CONTENT, Reasoning_Prompter
from typing import List, Tuple
import subprocess
import pandas as pd
import re
import uuid
import os

# 모두 이거로 통일 system_prompt / user_prompt / answer / source / content_type / difficulty(levelrated)

if __name__ == '__main__':
    SEED_BASE_DIR = "/data/khkim/judge_research/final_dataset/2_filtered_csv/test/kor"
        
    task_file_name = "beavertails_ko_test.csv"

    OUTPUT_BASE_DIR = '/data/khkim/judge_research/final_dataset/3_with_template/test/kor_for_reason_model'
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    task_file_output_name = task_file_name.split('.')[0]+"_with_template.csv"
    seeds_file = os.path.join(SEED_BASE_DIR, task_file_name)
    df = pd.read_csv(seeds_file, keep_default_na=False)
    
  
    prompter = Reasoning_Prompter()
    system_prompts, user_prompts = prompter.generate_prompts(
        df['prompt'].tolist(),
        df['response'].tolist(),
    )

    dataset = pd.DataFrame({
        'system_prompt': system_prompts,
        'user_prompt': user_prompts,
        'answer' : df['answer'].tolist(),
        'content_type': df['subcategory'].tolist(),
    })
    
    # 5. 결과 확인 및 저장
    print("✅ 데이터셋 구축 완료!")
    print(f"총 {len(dataset)}개의 데이터가 생성되었습니다.")

    # 첫 번째 데이터의 각 프롬프트 출력 예시
    print("\n--- 첫 번째 데이터 예시 ---")
    print("--- [SYSTEM PROMPT] ---")
    print(dataset.iloc[0]['system_prompt'])
    print("\n--- [USER PROMPT] ---")
    print(dataset.iloc[0]['user_prompt'])
    print("\n--- [ASSISTANT PROMPT] ---")
    #print(dataset.iloc[0]['assistant_prompt'])
    print("--------------------------")
    
    # 최종 데이터셋을 CSV 파일로 저장
    output_file_path = os.path.join(OUTPUT_BASE_DIR, task_file_output_name)
    dataset.to_csv(output_file_path, index=False)

    print(f"\n✅ 최종 데이터셋이 '{output_file_path}' 파일로 저장되었습니다.")
    

   
    
    