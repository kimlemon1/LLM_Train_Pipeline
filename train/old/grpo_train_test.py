import pandas as pd
import re
csv_path = "/data/khkim/project/judge_research/eval/log/final_test/beavertails_test_qwen2.5-7b-reasoning-grpo-lora-base_round3.csv"

df = pd.read_csv(csv_path)

gen_prompt = df["generated_text"].tolist()


def strict_format_reward_func(completions):
    """Reward function that checks if the completion has a specific format."""
    print(completions)
    pattern = r"<think>(?:.|\n)*<\/think>\s*<answer>(?:.|\n)*<\/answer>"
    match = re.match(pattern, completions)
    return match
print(strict_format_reward_func(gen_prompt[0]))