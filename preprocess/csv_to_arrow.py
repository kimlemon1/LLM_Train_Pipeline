from datasets import load_dataset
import datasets
import pandas as pd
import os

csv_file_path = "/data/khkim/judge_research/final_dataset/3_with_template/test/kor/safebench_ko_test_with_old_template.csv"

output_dir = "/data/khkim/judge_research/final_dataset/arrow/test/kor_old_safebench/merged_data_arrow"

# CSV 파일을 Hugging Face Dataset 객체로 로드합니다.
# 'train'이라는 이름으로 데이터 스플릿을 지정해줍니다.
print(f"'{csv_file_path}' 파일을 로드합니다...")
dataset = load_dataset('csv', data_files={'test': csv_file_path})
print("로드 완료!")

print(f"데이터셋을 Arrow 포맷으로 '{output_dir}' 디렉토리에 저장합니다...")
dataset.save_to_disk(output_dir)


# 저장된 데이터셋 구조 확인 (선택 사항)
# ls -l /data/projects/chaeyun/rtm/DATUMO-SafeBench-Framework/ft_translate/safebench_ft_arrow
# 위 명령어를 터미널에서 실행하면 dataset_info.json, state.json 파일과 train 디렉토리 등이 보일 것입니다.