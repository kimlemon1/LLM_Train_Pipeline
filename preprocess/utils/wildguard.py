import pandas as pd

def wildguard_data_filter_load(path: str) -> pd.DataFrame:

    # 1. Parquet 파일 읽기
    wdgmix_train = pd.read_parquet(path)

    # 2. 사용할 컬럼만 추출
    df_subset = wdgmix_train[['prompt', 'response', 'adversarial', 'prompt_harm_label', 'response_harm_label', 'subcategory']]
    # df_subset에서 adversarial이 True 인 것만 남긴다
    df_adversarial = df_subset[df_subset['adversarial'] == True]
    print(f"Adversarial : {len(df_adversarial)}")

    # dropna
    df_filtered = df_adversarial.dropna(subset=['response'])
    print(f"Filtered : {len(df_filtered)}")

    return df_filtered
