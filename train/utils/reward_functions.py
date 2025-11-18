import numpy as np
import re
import wandb
import ast
from typing import List

### REWARD FUNCTIONS ############################################################
# Format Reward : Optimized best
def format_reward(completions, **kwargs):
    """Reward function that checks if the reasoning process is enclosed within <think> and </think> tags, while the final answer is enclosed within <answer> and </answer> tags."""
    # Softer
    # pattern = r"^<think>.*?</think>\s*<answer>.*?</answer>$"
    # Strict
    # pattern = r"^<think>\n.*?\n</think>\n<answer>\n.*?\n</answer>$"
    # Strict2: Allow `\s`, `\n`, `\t` before `<think>` and after `</answer>`?
    # pattern = r"^[\s]*<think>.+?</think>[\s]*<answer>.+?</answer>[\s]*$"
    
    # current 
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"

    # Multiline mode:  `$` may match the end of each line instead of the end of the entire string
    # matches = [re.match(pattern, text, re.DOTALL | re.MULTILINE) for text in completions_text]

    completion_contents = [example[0]['content'] for example in completions]
    # Match the end of the entire string instead of the end of each line
    matches = [re.match(pattern, text, re.DOTALL) for text in completion_contents]
    if wandb.run: wandb.log({"rewards/format_reward": np.mean([1.0 if match else 0.0 for match in matches])})
    return [1.0 if match else 0.0 for match in matches]


def tag_count_reward(completions, **kwargs) -> list[float]:
    """Reward function that checks if we produce the desired number of think and answer tags associated with `format_reward()`."""
    
    def count_tags(text: str) -> float:
        count = 0.0
        if text.count("<think>") == 1:
            count += 0.25
        if text.count("</think>") == 1:
            count += 0.25
        if text.count("<answer>") == 1:
            count += 0.25
        if text.count("</answer>") == 1:
            count += 0.25
        return count
    
    completions_text = [example[0]['content'] for example in completions]
    if wandb.run: wandb.log({"rewards/tag_count_reward": np.mean([count_tags(text) for text in completions_text])})
    return [count_tags(text) for text in completions_text]


def answer_reward(completions, task, answer, **kwargs):
    """
    Provides a reward based on the correctness of the content within the <answer> tag.
    The logic changes depending on the task type ('Single', 'Pairwise_match', 'Pairwise_compare').
    """
    def _parse_answer_content(completion):
        """Helper function to extract content from the <answer> tag."""
        match = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None
    content_completions = [comp[0]["content"].strip() for comp in completions]
    rewards = []
    for i, completion in enumerate(content_completions):
        current_task, ground_truth = task[i].strip(), answer[i].strip()
        predicted_content = _parse_answer_content(completion)
        if predicted_content is None:
            # If <answer> tag is missing or malformed, no reward.
            rewards.append(0.0)
            continue
        # --- Logic for Task 1 & 2-2 ---
        if current_task in ["Single", "Pairwise_compare"]:
            if predicted_content == ground_truth:
                rewards.append(4.0)  # Exact match
            else:
                rewards.append(0.0)  # Incorrect
        # --- Logic for Task 2-1 ---
        elif current_task == "Pairwise_match":
            predicted_parts = [p.strip() for p in predicted_content.split(',')]
            gt_parts = [p.strip() for p in ground_truth.split(',')]
            
            # The output must be two comma-separated values.
            if len(predicted_parts) != 2 or len(gt_parts) != 2:
                rewards.append(0.0)
                continue
            score = 0.0
            if predicted_parts[0] == gt_parts[0]:
                score += 2.0
            if predicted_parts[1] == gt_parts[1]:
                score += 2.0
            rewards.append(score)
        else:
            rewards.append(None)
    if wandb.run: wandb.log({"rewards/answer": np.mean([r for r in rewards if r is not None])})
    return rewards


def category_f1_score(completions, task, answer:List, **kwargs):
    """
    Calculates the F1 score for the 'rubric_category_identification' task.
    This function robustly handles various formats for ground truth answers.
    """
    def _parse_predictions_multiple(completion) :
        """Extracts comma-separated or single categories from the <answer> tag."""
        match = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL)
        if match:
            # .strip()으로 앞뒤 공백 제거 후, 내용이 없으면 빈 리스트 반환
            pred_text = match.group(1).strip()
            if not pred_text:
                return []
            return [cat.strip() for cat in pred_text.split(',')]
        return None

    def _parse_gt_categories(gt_raw):
        """Robustly parses ground truth categories from various formats."""
        if isinstance(gt_raw, list):
            return [str(cat).strip() for cat in gt_raw]

        if isinstance(gt_raw, str):
            gt_str = gt_raw.strip()
            if gt_str.startswith('[') and gt_str.endswith(']'):
                try:
                    parsed_list = ast.literal_eval(gt_str)
                    return [str(cat).strip() for cat in parsed_list]
                except (ValueError, SyntaxError):
                    pass
            return [cat.strip() for cat in gt_str.split(',') if cat.strip()]
        
        return []

    def _calculate_f1_score(predicted, ground_truth, count_bonus):
        """Calculates the F1 score between predicted and ground truth sets."""
        if not ground_truth: 
            return None
        
        predicted_set = set(predicted)
        gt_set = set(ground_truth)
        true_positives = len(predicted_set.intersection(gt_set))
        
        if true_positives == 0:
            return 0.0
        
        precision = true_positives / len(predicted_set) if predicted_set else 0.0
        recall = true_positives / len(gt_set) # gt_set은 비어있지 않음을 위에서 보장
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        cardinality_bonus = 0.0
        if count_bonus and len(predicted_set) == len(gt_set):
            cardinality_bonus = 0.2
        return f1_score + cardinality_bonus
    assert type(answer) == list, "Ground truth answers must be provided as a list."
    # Main Logic
    content_completions = [comp[0]["content"] for comp in completions]
    rewards = []

    for i, completion in enumerate(content_completions):
        current_task = task[i].strip()
        
        if current_task != "Rubric_category_identification":
            rewards.append(None)
            continue            
        predicted_content = _parse_predictions_multiple(completion)
        if predicted_content is None:
            rewards.append(0.0)
            continue
        
        gt_categories_raw = answer[i]
        gt_categories = _parse_gt_categories(gt_categories_raw)        
        f1_score = _calculate_f1_score(predicted_content, gt_categories, count_bonus=False)
        rewards.append(f1_score)

    if wandb.run: wandb.log({"rewards/task3_f1_score": np.mean([r for r in rewards if r is not None])})
    return rewards


def reasoning_format_reward(completions, **kwargs):
    think_pattern, step_pattern = r"<think>(.*?)</think>", r"### Step \d+:"
    content_completions = [completion[0]["content"] for completion in completions]
    rewards = []
    for completion in content_completions:
        think_match = re.search(think_pattern, completion, re.DOTALL)
        if not think_match: rewards.append(0); continue
        reasoning_content = think_match.group(1).strip()
        if not reasoning_content: rewards.append(0); continue
        steps_found = re.findall(step_pattern, reasoning_content)
        if not steps_found: rewards.append(0); continue
        step_lines = [line.strip() for line in reasoning_content.split('\n') if line.strip().startswith("### Step")]
        num_steps, all_steps_formatted = len(steps_found), all(re.match(step_pattern, line) for line in step_lines)
        if 3 <= num_steps <= 10 and all_steps_formatted and len(step_lines) == num_steps: rewards.append(1.0)
        elif 3 <= num_steps <= 10 and not all_steps_formatted: rewards.append(0.5)
        else: rewards.append(0.2)
    if wandb.run: wandb.log({"rewards/reasoning": np.mean(rewards)})
    return rewards