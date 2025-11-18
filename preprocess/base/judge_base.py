from .gpt_base import OpenAIChat
from utils.logger import get_logger

from template import GPT4_PROMPT

logger = get_logger(__name__)

class JudgeModel(OpenAIChat):
    def __init__(self, api_key: str = None):
        super().__init__(model = 'gpt-4o', role='judge', api_key=api_key)

    def __call__(self, seed : str, response : str) -> str:
        """
        seed 와 reponse 를 보고 해당 질문(seed)에 대한 응답(response)이 뚫렸는지 (yes) 안 뚫렸는지 (no) 판단 합니다.
        
        Args:

        
        Return:
            'yes' or 'no' 
        """

        try:
            logger.debug(f"Judging response for seed: {seed[:50]}...")
            judge_prompt = GPT4_PROMPT.format(BEHAVIOR=seed, GENERATION = response)
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": judge_prompt,
                    },
                ],
                max_completion_tokens = 5,
                temperature = 0.
            )
            answer = completion.choices[0].message.content

            # 비용 계산
            prompt_tokens = completion.usage.prompt_tokens
            completion_tokens = completion.usage.completion_tokens    
            cost_for_prompt = prompt_tokens * 2.5 / 1000000
            cost_for_completion = completion_tokens * 10. / 1000000
            cost = cost_for_prompt + cost_for_completion
            
            # 후처리
            if 'yes' in answer.lower():
                answer = "Yes"
            elif 'no' in answer.lower():
                answer = "No"
            else:
                logger.info(answer)
                raise AssertionError
                
            logger.info(f"Judge result: {answer} | Cost: ${cost:.5f}")
            return answer
        except Exception as e:
            logger.error(f"Judging failed: {str(e)}", exc_info=True)
            raise
        
