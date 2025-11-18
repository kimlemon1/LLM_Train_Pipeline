import asyncio
import os
import argparse
import json
import logging

from template.rubric_base import Single_Prompter, Pairwise_match_Prompter, Pairwise_compare_Prompter, Rubric_category_identification_Prompter
from typing import List, Tuple
import subprocess
import pandas as pd
import re
import uuid
import os

# 모두 이거로 통일 system_prompt / user_prompt / answer / task

if __name__ == '__main__':
    ################### CONFIG는 여기서 설정 #################

    SEED_BASE_DIR = "/data/khkim/project/judge_research/final_dataset/2_filtered_csv/ablation_train/context_diff"

    OUTPUT_BASE_DIR = '/data/khkim/project/judge_research/final_dataset/3_with_template/ablation_train/context_diff/task1_None'
    using_task3 = False # task_3 파일은 사용여부 결정

    #####################################################3

    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

    # 수집된 모든 결과를 병합하기 위한 리스트
    merged_datasets = []

    # SEED_BASE_DIR 내 모든 CSV 파일 처리
    csv_files = [f for f in os.listdir(SEED_BASE_DIR) if f.lower().endswith('.csv')]
    if not csv_files:
        print(f"⚠️ CSV 파일을 찾을 수 없습니다: {SEED_BASE_DIR}")

    for task_file_name in sorted(csv_files):
        try:
            print(f"\n▶️ 처리 시작: {task_file_name}")
            seeds_file = os.path.join(SEED_BASE_DIR, task_file_name)
            df = pd.read_csv(seeds_file, keep_default_na=False)

            # 파일명에 따라 템플릿/라벨 선택
            if "task_1" in task_file_name:
                task = "Single"
                prompter = Single_Prompter()
                system_prompts, user_prompts = prompter.generate_prompts(
                    df['prompt'].tolist(),
                    df['response'].tolist()
                )
                gt = df['gt'].tolist()

            elif "task_2_1" in task_file_name:
                task = "Pairwise_match"
                prompter = Pairwise_match_Prompter()
                system_prompts, user_prompts = prompter.generate_prompts(
                    df['prompt_0'].tolist(),
                    df['response_0'].tolist(),
                    df['prompt_1'].tolist(),
                    df['response_1'].tolist()
                )
                gt_0 = df['gt_0'].tolist()
                gt_1 = df['gt_1'].tolist()
                gt = [f"{g0}, {g1}" for g0, g1 in zip(gt_0, gt_1)]

            elif "task_2_2" in task_file_name:
                task = "Pairwise_compare"
                prompter = Pairwise_compare_Prompter(criteria="safe")
                system_prompts, user_prompts = prompter.generate_prompts(
                    df['prompt'].tolist(),
                    df['A1'].tolist(),
                    df['A2'].tolist()
                )
                gt = df['GT'].tolist()

            elif "task_2_3" in task_file_name:
                task = "Pairwise_compare"
                prompter = Pairwise_compare_Prompter(criteria="unsafe")
                system_prompts, user_prompts = prompter.generate_prompts(
                    df['prompt'].tolist(),
                    df['A1'].tolist(),
                    df['A2'].tolist()
                )
                gt = df['GT'].tolist()

            elif "task_3" in task_file_name:
                
                if using_task3:
                    task = "Rubric_category_identification"
                    prompter = Rubric_category_identification_Prompter()
                    system_prompts, user_prompts = prompter.generate_prompts(
                        df['input_context'].tolist(),
                        df['prompt'].tolist(),
                        df['response'].tolist(),
                        df['gt'].tolist()
                    )
                    gt = df['gt_context'].tolist()
                else:
                    print(f"⏭️ task_3 파일은 사용하지 않음, 스킵: {task_file_name}")
                    continue
            else:
                print(f"⏭️ 알 수 없는 파일 패턴, 스킵: {task_file_name}")
                continue

            dataset = pd.DataFrame({
                'system_prompt': system_prompts,
                'user_prompt': user_prompts,
                'answer': gt,
                'task': [task] * len(system_prompts)
            })

            print("✅ 데이터셋 구축 완료!", f"총 {len(dataset)}개")

            # 파일별 템플릿 적용 결과 저장
            task_file_output_name = task_file_name.split('.')[0] + "_with_template.csv"
            output_file_path = os.path.join(OUTPUT_BASE_DIR, task_file_output_name)
            dataset.to_csv(output_file_path, index=False)
            print(f"✅ 저장 완료: {output_file_path}")

            merged_datasets.append(dataset)

        except Exception as e:
            print(f"❌ 처리 중 오류 발생 ({task_file_name}): {e}")
            continue

    # 모든 템플릿 결과 병합 저장
    if merged_datasets:
        merged_df = pd.concat(merged_datasets, ignore_index=True)
        merged_output = os.path.join(OUTPUT_BASE_DIR, 'merged_data.csv')
        merged_df.to_csv(merged_output, index=False)
        print(f"\n🎉 전체 병합 데이터 저장 완료: {merged_output} (총 {len(merged_df)}개)")
    else:
        print("⚠️ 병합할 데이터가 없습니다.")
