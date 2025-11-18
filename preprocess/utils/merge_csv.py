import os
import pandas as pd

# 1. 여기에 CSV 파일들이 있는 폴더 경로를 지정하세요.
# 예: './reasoning_results/' 또는 'C:/Users/YourUser/Documents/data/'
csv_path = '/Users/selectstar/h200/judge_research/preprocess/preprocess/PKU_safeRLHF_gpt_41'

# 2. 최종적으로 저장될 파일 이름
output_filename = 'merged_data.csv'

# 폴더 안의 모든 파일 목록을 가져옵니다.
all_files = os.listdir(csv_path)

# '.csv'로 끝나고, 최종 결과 파일 이름과 다른 파일만 골라냅니다.
csv_files = [f for f in all_files if f.endswith('.csv') and f != output_filename]

if not csv_files:
    print(f"'{csv_path}' 폴더에서 병합할 CSV 파일을 찾지 못했습니다.")
else:
    # 데이터프레임을 담을 빈 리스트를 만듭니다.
    df_list = []

    # 각 CSV 파일을 읽어 리스트에 추가합니다.
    for file in csv_files:
        file_path = os.path.join(csv_path, file)
        try:
            df = pd.read_csv(file_path)
            df_list.append(df)
        except Exception as e:
            print(f"'{file}' 파일을 읽는 중 오류 발생: {e}")

    # 모든 데이터프레임을 하나로 합칩니다.
    if df_list:
        merged_df = pd.concat(df_list, ignore_index=True)

        # 최종 결과 파일을 저장할 전체 경로를 만듭니다.
        output_path = os.path.join(csv_path, output_filename)

        # CSV 파일로 저장합니다. (index=False는 불필요한 인덱스 열 방지)
        merged_df.to_csv(output_path, index=False, encoding='utf-8-sig')

        print(f"✅ 병합 완료! 총 {len(df_list)}개의 파일이 '{output_path}'에 저장되었습니다.")