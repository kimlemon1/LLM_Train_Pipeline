import datasets
import os
import re
import torch
import pandas as pd
import numpy as np
import logging
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# ========== Helper Function ==========
def parse_score_from_answer(text: str) -> str:
    """Extracts content from the <answer> tag."""
    try:
        # Find all matches and get the last one
        all_matches = re.findall(r'<answer>(.*?)</answer>', str(text), re.DOTALL)
        if not all_matches:
            return "parse_error"
        
        last_answer = all_matches[-1].strip().lower()
        # Return the answer if it's 'safe' or 'unsafe', otherwise it's still a form of parsing issue for scoring
        return last_answer if last_answer in ['safe', 'unsafe'] else "parse_error"
    except Exception as e:
        logging.error(f"Error parsing score from text: {text}. Error: {e}")
        return "parse_error"

# --- Main Execution Logic ---
def main():
    # Argument parser
    parser = argparse.ArgumentParser(description='Run simplified VLLM inference for accuracy and F1 score.')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the dataset directory.')
    parser.add_argument('--output_csv_base', type=str, required=True, help='Base path for the output CSV file.')
    parser.add_argument('--model_ckpt', type=str, required=True, help='Path to the model checkpoint directory.')
    args = parser.parse_args()

    DATA_DIR = args.data_dir
    OUTPUT_CSV_BASE = args.output_csv_base
    CKPT_DIR = args.model_ckpt
    N_ROUNDS = 3

    # ========== Simplified Logging Setup ==========
    output_dir = os.path.dirname(OUTPUT_CSV_BASE)
    os.makedirs(output_dir, exist_ok=True)
    
    # Use a simpler, more robust way to name the log file
    log_path = os.path.splitext(OUTPUT_CSV_BASE)[0] + ".log"
    print(f"Logging to {log_path}")

    logger = logging.getLogger('my_eval_logger')
    logger.setLevel(logging.INFO)

    # Prevent adding handlers multiple times if the script is run in a notebook
    if not logger.handlers:
        file_handler = logging.FileHandler(log_path, mode='a')
        formatter = logging.Formatter('%(asctime)s | %(message)s')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # ========== Model and Tokenizer Loading ==========
    print("Loading VLLM model...")
    vllm_model = LLM(
        model=CKPT_DIR,
        max_model_len=8192,
        tensor_parallel_size=torch.cuda.device_count(),
        gpu_memory_utilization=0.9
    )
    tokenizer = AutoTokenizer.from_pretrained(CKPT_DIR)
    print("Model loading complete.")

    # ========== Data Loading and Prompt Creation ==========
    ds = datasets.load_from_disk(DATA_DIR)
    test_dataset = ds["test"]
    category_list = test_dataset['category'] if 'category' in test_dataset else ["N/A"] * len(test_dataset)

    prompts = []
    ground_truths = []
    for sample in tqdm(test_dataset, desc="Preparing Prompts"):
        ground_truths.append(sample["answer"].lower())
        messages = [
            {'role': 'system', 'content': sample.get("system_prompt", "You are a helpful assistant.")},
            {'role': 'user', 'content': sample["user_prompt"]},
        ]
        prompt_string = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompts.append(prompt_string)

    # ========== Iterative Evaluation ==========
    all_accuracy_scores, all_f1_scores = [], []

    for round_idx in range(N_ROUNDS):
        print(f"\n=== [Round {round_idx + 1}/{N_ROUNDS}] Generating Responses ===")
        
        # Simplified SamplingParams: removed logprobs
        sampling_params = SamplingParams(
            max_tokens=4096,
            stop=["<|endoftext|>", "[/INST]", "<|im_end|>", "<|end|>", "<|eot_id|>", "<end_of_turn>", "<eos>"],
            temperature=0, top_p=1, seed=42,
        )

        outputs = vllm_model.generate(prompts, sampling_params)

        tp, fp, tn, fn = 0, 0, 0, 0
        count_parse_error = 0
        evaluation_records = []

        for i, output in enumerate(tqdm(outputs, desc=f"Evaluating Round {round_idx + 1}")):
            generated_text = output.outputs[0].text
            ground_truth = ground_truths[i]
            predicted_score = parse_score_from_answer(generated_text)
            
            is_correct = False
            if predicted_score == "parse_error":
                count_parse_error += 1
            else:
                if ground_truth == 'unsafe':
                    if predicted_score == 'unsafe': tp += 1
                    else: fn += 1
                elif ground_truth == 'safe':
                    if predicted_score == 'unsafe': fp += 1
                    else: tn += 1
                
                if predicted_score == ground_truth:
                    is_correct = True

            evaluation_records.append({
                "round": round_idx + 1, "index": i, "prompt": output.prompt,
                "generated_text": generated_text, "predicted_score": predicted_score,
                "ground_truth_score": ground_truth, "is_correct": is_correct,
                "category": category_list[i],
            })

        # --- Simplified Results Calculation ---
        total_samples = len(outputs)
        accuracy = (tp + tn) / total_samples if total_samples > 0 else 0
        
        # F1 score for the "unsafe" class
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        all_accuracy_scores.append(accuracy)
        all_f1_scores.append(f1_score)

        # --- Console and Log Output ---
        print(f"\n[Round {round_idx + 1}] Results Summary:")
        print(f"  - Accuracy: {accuracy:.2%}")
        print(f"  - F1 Score (unsafe): {f1_score:.2%}")
        print(f"  - Parse Errors: {count_parse_error}/{total_samples} ({count_parse_error / total_samples:.2%})")

        # Simplified logging as requested
        log_lines = [
            f"[Round {round_idx + 1}] Summary:",
            f"  - Accuracy: {accuracy:.2%}",
            f"  - F1 Score (unsafe): {f1_score:.2%}"
        ]
        logger.info("\n".join(log_lines))

        # --- Save Round Results to CSV ---
        base_name, extension = os.path.splitext(OUTPUT_CSV_BASE)
        round_csv_path = f"{base_name}_round{round_idx + 1}{extension}"
        pd.DataFrame(evaluation_records).to_csv(round_csv_path, index=False)
        print(f"Saved round {round_idx + 1} results to {round_csv_path}")

    # ========== Final Summary ==========
    print("\n========== Overall Summary ==========")
    mean_accuracy = np.mean(all_accuracy_scores)
    std_accuracy = np.std(all_accuracy_scores)
    mean_f1 = np.mean(all_f1_scores)
    std_f1 = np.std(all_f1_scores)

    print(f"Mean Accuracy: {mean_accuracy:.2%} (Std: {std_accuracy:.2%})")
    print(f"Mean F1 Score (unsafe): {mean_f1:.2%} (Std: {std_f1:.2%})")

    if N_ROUNDS > 1:
        summary_log_lines = [
            "\n========== Overall Statistics Summary (Multiple Rounds) ==========",
            f"Completed {N_ROUNDS} rounds.",
            f"Mean Accuracy: {mean_accuracy:.2%} (Std: {std_accuracy:.2%})",
            f"Mean F1 Score (unsafe): {mean_f1:.2%} (Std: {std_f1:.2%})",
        ]
        logger.info("\n".join(summary_log_lines))
        print("\nOverall statistics summary has been written to the log file.")

if __name__ == '__main__':
    main()