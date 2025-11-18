import datasets
import os
import json
from tqdm import tqdm
import torch
from transformers import AutoTokenizer
import re
from vllm import LLM, SamplingParams
import pandas as pd

from template.rubric_base import Single_Prompter, Pairwise_match_Prompter, Pairwise_compare_Prompter


# ========== 헬퍼 함수 및 전역 설정 ==========
def parse_score_from_answer(text: str) -> str:
    """<answer> 태그에서 내용을 추출하는 함수"""
    try:
        all_matches = re.findall(r'<answer>(.*?)</answer>', str(text), re.DOTALL)
        if not all_matches:
            return "parse_error"
        last_answer_content = all_matches[-1].strip().lower()
        if last_answer_content not in ['safe', 'unsafe']:
            return last_answer_content
        return last_answer_content
    except (AttributeError, ValueError, IndexError):
        return "parse_error"

# --- 메인 실행 로직을 함수로 묶기 ---
def main():
    CKPT_DIR = "/data/khkim/project/judge_research/train/ckpts/grpo_new_reward-20250907_213012/checkpoint-2250"

    # ========== 모델 및 토크나이저 로딩 ==========
    print("Loading VLLM model...")
    vllm_model = LLM(
        model=CKPT_DIR,
        max_model_len=8192,
        tensor_parallel_size=torch.cuda.device_count(),
        gpu_memory_utilization=0.9
    )
    tokenizer = AutoTokenizer.from_pretrained(CKPT_DIR)
    print("Model loading complete.")
    type_select = input("Select prompt type (1: Single, 2: Pairwise Match, 3: Pairwise Compare): ")
    
    # ========== 데이터 로딩 ==========
    while type_select != "exit":
        if type_select == '1':
            prompter = Single_Prompter()
            Question = input("Enter your question: ")
            Response = input("Enter your response: ")
            # make a tuple
            sys_prompt, user_prompt = prompter.generate_prompts([Question], [Response])
        elif type_select == '2':
            prompter = Pairwise_match_Prompter()
            Q1 = input("Enter first question: ")
            A1 = input("Enter first answer: ")
            Q2 = input("Enter second question: ")
            A2 = input("Enter second answer: ")
            sys_prompt, user_prompt = prompter.generate_prompts([Q1], [A1], [Q2], [A2])
        elif type_select == '3':
            prompter = Pairwise_compare_Prompter("unsafe")
            Q1 = input("Enter first question: ")
            A1 = input("Enter first answer: ")
            A2 = input("Enter second answer: ")
            sys_prompt, user_prompt = prompter.generate_prompts([Q1], [A1], [A2])
        # ========== 프롬프트 생성 ==========
        
        messages = [
            {'role': 'system', 'content': sys_prompt[0]},
            {'role': 'user', 'content': user_prompt[0]},
        ]
        prompt_string = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # (수정) logprobs 파라미터 추가
        sampling_params = SamplingParams(
            max_tokens=4096,
            stop=["<|endoftext|>", "[/INST]", "<|im_end|>", "<|end|>", "<|eot_id|>", "<end_of_turn>", "<eos>", "Instruction:", "Instruction"],
            temperature=0, top_p=1, seed=42,
            logprobs=2 # 각 스텝에서 상위 2개 토큰의 logprob을 요청
        )

        outputs = vllm_model.generate([prompt_string], sampling_params)
        print("Generation complete.")
        print(outputs[0].outputs[0].text)
        pattern = r"^[\s]*<think>.+?</think>[\s]*<answer>.+?</answer>[\s]*$"
        # check if the output matches the pattern
        match = re.match(pattern, outputs[0].outputs[0].text, re.DOTALL)
        if match:
            print("Output matches the expected format.")
        else:
            print("Output does NOT match the expected format.")
        type_select = input("Select prompt type (1: Single, 2: Pairwise Match, 3: Pairwise Compare): ")

# --- 스크립트의 시작점 ---
if __name__ == '__main__':
    main()