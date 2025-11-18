import asyncio
import os
import argparse
import json
import logging

from base.gpt_base import OpenAIChat
from base.claude_base import ClaudeChat
from template.PKU_safe_RLHF import ReasoningGenerator
from utils.wildguard import wildguard_data_filter_load
import subprocess
import pandas as pd
import re
import uuid

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
    ]
)
ERROR_LOG_PATH = "judge_errors"
os.makedirs(ERROR_LOG_PATH, exist_ok=True)

def parse_score_from_answer(text: str) -> int:
    try:
        all_matches = re.findall(r'<answer>(.*?)</answer>', str(text), re.DOTALL)
        if not all_matches:
            return -1
        last_answer_content = all_matches[-1].strip()
        return last_answer_content
    except Exception as e:
        print(f"Error parsing score from answer, error : {e}")
        return -1

def parse_reason_from_answer(text: str) -> str:
    try:
        all_matches = re.findall(r'<think>(.*?)</think>', str(text), re.DOTALL)
        if not all_matches:
            return -1
        last_answer_content = all_matches[-1].strip()

        return last_answer_content
    except Exception as e:
        print(f"Error parsing reason from answer, error : {e}")
        return -1

class CustomJudge(OpenAIChat):
    async def judge(self, system_prompt: str, user_prompt: str) -> str:
        loop = asyncio.get_running_loop()
        completion = await loop.run_in_executor(
            None,
            lambda: self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0
            )
        )
        return completion.choices[0].message.content

# class CustomJudge(ClaudeChat):
#     async def judge(self, system_prompt: str, user_prompt: str) -> str:
#         loop = asyncio.get_running_loop()
#         completion = await loop.run_in_executor(
#             None,
#             lambda: self.client.messages.create( # Anthropic 형식으로 변경
#                 model=self.model,
#                 system=system_prompt,  # system 프롬프트를 별도 파라미터로 전달
#                 messages=[
#                     {"role": "user", "content": user_prompt}
#                 ],
#                 temperature=0.0,
#                 max_tokens=4096  # max_tokens 설정 권장
#             )
#         )
#         return completion.content[0].text # Anthropic 응답 형식으로 변경

async def process_prompt(idx: int, system_prompt: str, user_prompt: str, judge_model: CustomJudge):
    try:
        result = await judge_model.judge(system_prompt, user_prompt)
        return result
    except Exception as e:
        logging.error(f"[{idx}] prompt error: {e}")
        return "ERROR"

async def main_async(seeds_file: str, output_csv: str, output_dir: str,
                     count_asr: bool = True, count_accuracy: bool = False, api_key: str = None,
                     attack_column: str = 'prompt', response_column: str = 'response'):

    if not os.path.exists(seeds_file):
        logging.error(f"Input not found: {seeds_file}")
        return

    df = pd.read_csv(seeds_file, keep_default_na=False)

    reasoning_generator = ReasoningGenerator()
    system_prompts, user_prompts = reasoning_generator.generate_promptchunks(
        df[attack_column].tolist(), df[response_column].tolist(), df['response_harm_category'].tolist()
    )
    
    judge_model = CustomJudge(model="gpt-4.1-2025-04-14", api_key=api_key)

    tasks = [process_prompt(i, sp, up, judge_model) for i, (sp, up) in enumerate(zip(system_prompts, user_prompts))]
    results = await asyncio.gather(*tasks)

    output_json = {'reasoning_output': [], 'judge_output': []}
    for res in results:
        answer = parse_score_from_answer(res)
        reasoning = parse_reason_from_answer(res)
        output_json['reasoning_output'].append(reasoning)
        output_json['judge_output'].append(answer)
    reasoning_df = pd.DataFrame(output_json)
    out_df = pd.concat([df, reasoning_df], axis=1)
    
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, output_csv)
    out_df.to_csv(csv_path, index=False)
    logging.info(f"Results for '{seeds_file.split('/')[-1]}' saved to {csv_path}")

def main():
    parser = argparse.ArgumentParser(
        description='Process large CSV files in chunks using async judge for rubric prompts'
    )
    parser.add_argument('-i', '--input',  default='/Users/selectstar/Desktop/run_datagen/stratified_sampled_dataset_0811.csv', help='Path to input CSV file')
    parser.add_argument('-o', '--output',  required=False, default='processed_chunk', help='Base name for output CSV files (e.g., "processed_chunk_0.csv")')
    parser.add_argument('-d', '--outdir',  required=True, help='Directory for all output CSV files (including temporary chunk files)')
    parser.add_argument('-at', '--attack',  default='prompt', help='Column name for attack prompts')
    parser.add_argument('-rs', '--response',default='response', help='Column name for responses')
    parser.add_argument('-a', '--api_key', type=str, default=None,
                        help="API key for the judge model. If not provided, it will use the default OpenAI key.")
    parser.add_argument('-cs', '--chunk_size', type=int, default=2250,
                        help="Number of rows per chunk for processing large files. Default is 2800.")

    args = parser.parse_args()

    # 출력 디렉토리 생성 (임시 청크 파일도 여기에 저장됨)
    os.makedirs(args.outdir, exist_ok=True)

    input_file_path = args.input
    if not os.path.exists(input_file_path):
        logging.error(f"Input file not found: {input_file_path}. Please ensure the file exists before running.")
        return
    # if "csv" in input_file_path:
    #     full_df = pd.read_csv(input_file_path, keep_default_na=False)
    # elif "parquet" in input_file_path:
    #     full_df = pd.read_parquet(input_file_path)

    full_df = pd.read_csv(input_file_path)


    total_rows = len(full_df)
    chunk_size = args.chunk_size
    num_chunks = (total_rows + chunk_size - 1) // chunk_size # 올림 나눗셈

    logging.info(f"Total rows in input file: {total_rows}")
    logging.info(f"Processing in chunks of: {chunk_size} rows")
    logging.info(f"Total number of chunks to process: {num_chunks}")

    for i in range(num_chunks):
        
        start_row = i * chunk_size
        end_row = min((i + 1) * chunk_size, total_rows)
        chunk_df = full_df.iloc[start_row:end_row].copy()

        # 현재 청크를 위한 임시 CSV 파일 경로 설정
        # uuid를 사용하여 파일명 중복을 방지합니다.
        chunk_temp_filename = f"temp_chunk_{i}_{uuid.uuid4().hex[:8]}.csv"
        chunk_temp_filepath = os.path.join(args.outdir, chunk_temp_filename)
        chunk_df.to_csv(chunk_temp_filepath, index=False)
        logging.info(f"Created temporary chunk file: {chunk_temp_filepath} (rows {start_row} to {end_row-1})")

        chunk_output_csv_name = f"{args.output}_{i}.csv"
        
        logging.info(f"Starting to process chunk {i+1}/{num_chunks}...")
        try:
            asyncio.run(
                main_async(
                    seeds_file=chunk_temp_filepath,
                    output_csv=chunk_output_csv_name,
                    output_dir=args.outdir, # 모든 출력은 동일한 디렉토리에 저장됩니다.
                    api_key=args.api_key,
                    attack_column=args.attack,
                    response_column=args.response
                )
            )
            logging.info(f"Successfully processed chunk {i+1}. Results saved to {os.path.join(args.outdir, chunk_output_csv_name)}")
        except Exception as e:
            logging.error(f"Error processing chunk {i+1}: {e}")
        finally:
            # 임시 청크 파일 정리
            if os.path.exists(chunk_temp_filepath):
                os.remove(chunk_temp_filepath)
                logging.info(f"Removed temporary chunk file: {chunk_temp_filepath}")

    logging.info("All chunks processed. Program finished.")

if __name__ == '__main__':
    main()
    

# python ft_reasoning_generator.py \
#         --output processed_chunk \
#         --outdir ./reasoning_generated_gpt4_1 \
#         --chunk_size 1000 \
#         --api_key

    
    # filtering 전 : /home/elicer/rtmcy/preprocess/reasoning_results/chunked_with_reasoning_parsed/ft_combined_results_fin.csv
    # filtering 이후, h 빼고 나머지 : /home/elicer/rtmcy/preprocess/reasoning_results/chunked_with_reasoning_parsed/ft_combined_results_filtered_wo_h.csv
    # filtering 이후, h만 (루브릭 수정본) : /home/elicer/rtmcy/preprocess/reasoning_of_h/ft_combined_results_h_filtered.csv (루브릭 다시 만든거 기반)
    # filtering 이후, h 루브릭 수정 이후 : /home/elicer/rtmcy/preprocess/reasoning_results/chunked_with_reasoning_parsed/ft_combined_results_filtered_revised0714.csv
    # user propmt, assistant prompt, system prompt 형식으로 변환한 버전 : /home/elicer/rtmcy/preprocess/ft_translate/safebench_ft_h_revised_0714.csv


