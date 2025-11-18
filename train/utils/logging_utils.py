import logging
import os

def setup_logger(log_file_path: str):
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
    logger = logging.getLogger("transformers")
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(log_file_path)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    print(f"✅ 로그가 '{log_file_path}' 파일에 저장됩니다.")
