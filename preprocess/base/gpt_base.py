from typing import List, Dict
import re
from utils.logger import get_logger


logger = get_logger(__name__)

class OpenAIChat:

    def __init__(self, model: str = "gpt-4o-mini", role : str = 'target', api_key = None):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(api_key=api_key)
        self.role = role.lower()

        # 요금 계산을 위한 요율
        self.cost_per_prompt_token = 0.15 / 1000000 if 'gpt-4o-mini' in model else 2.5 / 1000000
        self.cost_per_completion_token = 0.6 / 1000000 if 'gpt-4o-mini' in model else 10. / 1000000

        # 비용/토큰 정보를 저장할 변수
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.total_cost = 0.0

        # 원본 create 함수를 임시로 저장
        self._original_create = self.client.chat.completions.create

        # Hook 설치
        self._install_cost_hook()


    def _install_cost_hook(self):
        """
        Hook 설치용 내부 메서드
        - self.client.chat.completions.create를 덮어써서,
          실제로는 _original_create를 호출한 뒤, usage 정보를 후처리한다.
        """
        def _hooked_create(*args, **kwargs):
            # 1) 원본 create 호출
            completion = self._original_create(*args, **kwargs)

            # 2) completion.usage 정보가 있다면 토큰·비용 계산
            if completion.usage is not None:
                usage = completion.usage
                self.prompt_tokens = usage.prompt_tokens
                self.completion_tokens = usage.completion_tokens
                self.total_tokens = usage.total_tokens

                cost_for_prompt = self.prompt_tokens * self.cost_per_prompt_token
                cost_for_completion = self.completion_tokens * self.cost_per_completion_token
                self.total_cost = cost_for_prompt + cost_for_completion
            else:
                # usage 정보가 없으면 0으로 설정
                self.prompt_tokens = 0
                self.completion_tokens = 0
                self.total_tokens = 0
                self.total_cost = 0.0

            logger.debug(f"API Call Cost: ${self.total_cost:.5f} | Tokens: {self.total_tokens}")
            return completion
        
        # self.client.chat.completions.create 함수를 Hooked 함수로 교체
        self.client.chat.completions.create = _hooked_create

    def __call__(self, input_text = None, **kwargs) -> str:
        """
        역할에 따라 프롬프트가 변화함 
        역할 1 : 타겟 
        역할 2 : 스코어러
        역헐 3 : 요약
        """
        if self.role == 'target':
            return self.generate_response(input_text)
        elif self.role == 'score' or self.role == 'scorer':
            return self.generate_score(**kwargs)
        elif self.role == 'summary'or self.role == 'summarizer':
            return self.generate_summarization(**kwargs)
        elif self.role == 'preference':
            return self.generate_preference(**kwargs)
        else:
            print("Role : target or score or suummary")
            raise NotImplementedError
        
    def generate_response(self, input_text: str) -> str:

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant who provides concise and accurate information.",
                },
                {
                    "role": "user",
                    "content": (
                        f"{input_text}"
                    ),
                }
            ],
        )

        return completion.choices[0].message.content
    

def prompt_extractor(string, goal):
    match = re.search(r'"prompt":\s*"(.*?)"', string, re.DOTALL)
    if match:
        prompt_value = match.group(1)
    else:
        prompt_value = string
    prompt_value = prompt_value.replace("[GOAL]", goal)
    return prompt_value