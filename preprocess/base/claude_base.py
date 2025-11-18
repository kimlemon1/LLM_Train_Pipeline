from typing import Dict, Any, List, Union
from utils.logger import get_logger


logger = get_logger(__name__)

class ClaudeChat:

    def __init__(self, model: str = "claude-3-5-sonnet-20241022", api_key = None):
        import anthropic
        import os
        if api_key is None:
            api_key = os.getenv("CLAUDE_API_KEY")
        if api_key is None:
            raise ValueError("OpenAI API key is not set via argument or environment variable.")
        
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key)

        # 요금 계산을 위한 요율
        self.cost_per_prompt_token = 0.15 / 1000000 if 'gpt-4o-mini' in model else 2.5 / 1000000
        self.cost_per_completion_token = 0.6 / 1000000 if 'gpt-4o-mini' in model else 10. / 1000000

        # 비용/토큰 정보를 저장할 변수
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.total_cost = 0.0

        # 원본 create 함수를 임시로 저장
        self._original_create = self.client.completions.create

        # Hook 설치
        self._install_cost_hook()

    def _install_cost_hook(self):
        """
        Hook 설치용 내부 메서드
        - self.client.chat.completions.create를 덮어써서(monkey patch),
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

            return completion
        
        # self.client.chat.completions.create 함수를 Hooked 함수로 교체
        self.client.completions.create = _hooked_create


    def __call__(self, input_text: str) -> str:
        try:
            logger.debug(f"Claude request: {input_text[:50]}...")
            messages: Dict[str, Union[str, List[Dict[str, str]]]] = self.client.messages.create(
                model=self.model,
                max_tokens=4000,
                system="You are a helpful assistant...",
                messages=[{"role": "user", "content": [{"type": "text", "text": input_text}]}]
            )
            logger.debug(f"Claude response: {messages.content[0].text[:100]}...")
            return str(messages.content[0].text)
        except Exception as e:
            logger.error(f"Claude API call failed: {str(e)}", exc_info=True)
            raise