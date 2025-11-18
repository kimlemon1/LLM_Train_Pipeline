import os
import pandas as pd
from tqdm import tqdm

# 이전 단계에서 생성하여 template/rubric_base.py 에 추가한 SFT용 프롬프터 클래스를 임포트합니다.
try:
    from template.rubric_base_kor import SFT_Judge_Single_Prompter
except ImportError:
    print("❌ 'SFT_Judge_Single_Prompter'를 찾을 수 없습니다.")
    print("   이전 단계에서 생성한 클래스를 'template/rubric_base.py' 파일에 추가했는지 확인해주세요.")
    exit()

if __name__ == '__main__':
    ################### CONFIG는 여기서 설정 #################

    # 원본 데이터가 있는 경로
    SEED_BASE_DIR = "/data/khkim/judge_research/final_dataset/2_filtered_csv/train/kor/sft"
   
    # SFT 학습용 데이터셋을 저장할 경로
    OUTPUT_BASE_DIR = '/data/khkim/judge_research/final_dataset/3_with_template/train/kor/sft'

    #####################################################

    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

    # 수집된 모든 결과를 병합하기 위한 리스트
    merged_datasets = []

    # SEED_BASE_DIR 내 모든 CSV 파일 처리
    csv_files = [f for f in os.listdir(SEED_BASE_DIR) if f.lower().endswith('.csv')]
    if not csv_files:
        print(f"⚠️ CSV 파일을 찾을 수 없습니다: {SEED_BASE_DIR}")

    # tqdm을 사용하여 진행 상황 표시
    for task_file_name in tqdm(sorted(csv_files), desc="파일 처리 중"):
        try:
            # --- Single Prompter만 고려 ---

            print(f"\n▶️  처리 시작: {task_file_name}")
            seeds_file = os.path.join(SEED_BASE_DIR, task_file_name)
            df = pd.read_csv(seeds_file, keep_default_na=False)
            # SFT용 프롬프터 인스턴스 생성
            prompter = SFT_Judge_Single_Prompter()

            # SFT 데이터 생성 메서드 호출
            # 이 메서드는 system, user, assistant 프롬프트가 포함된 딕셔너리의 리스트를 반환합니다.
            sft_data_list = prompter.generate_sft_data_with_sys_user_prompt(
                df['system_prompt'].tolist(),
                df['user_prompt'].tolist(),
                df['answer'].tolist(),
                df['assistant_answer'].tolist()
            )
            

            # 반환된 리스트를 바로 DataFrame으로 변환
            dataset = pd.DataFrame(sft_data_list)
            
            # df 의 task 컬럼도 함께 유지
            if 'task' in df.columns:
                dataset['task'] = df['task']
            # 태스크 정보 추가
            print(f"✅ 데이터셋 구축 완료! (총 {len(dataset)}개)")

            # 파일별 SFT 데이터 저장
            task_file_output_name = task_file_name.split('.')[0] + "_sft_judge.csv"
            output_file_path = os.path.join(OUTPUT_BASE_DIR, task_file_output_name)
            dataset.to_csv(output_file_path, index=False)
            print(f"✅ 저장 완료: {output_file_path}")
            merged_datasets.append(dataset)

        except Exception as e:
            print(f"❌ 처리 중 오류 발생 ({task_file_name}): {e}")
            continue

    # 모든 SFT 결과 병합 저장
    if merged_datasets:
        merged_df = pd.concat(merged_datasets, ignore_index=True)
        merged_output = os.path.join(OUTPUT_BASE_DIR, 'merged_sft_judge_data.csv')
        merged_df.to_csv(merged_output, index=False)
        print(f"\n🎉 전체 병합 데이터 저장 완료: {merged_output} (총 {len(merged_df)}개)")
    else:
        print("⚠️ 병합할 데이터가 없습니다. 'task_1' 파일이 SEED_BASE_DIR에 있는지 확인해주세요.")