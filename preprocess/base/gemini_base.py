"""
GEMINI 무료 한도 설정 데코레이터 사용
"""

import threading
from typing import List, Dict, Any
from functools import wraps
import time
import os

class GlobalRateLimiter:
    def __init__(self, free_restriction=True, requests_per_minute=10, requests_per_day=1450):
        self.free_restriction = free_restriction
        self.requests_per_minute = requests_per_minute
        self.requests_per_day = requests_per_day
        self.interval = 60 / requests_per_minute
        self.last_call = 0
        self.daily_window_start = time.time()
        self.daily_count = 0
        self.lock = threading.Lock()

    def wait_if_needed(self):
        now = time.time()
        # 하루(86400초) 경과 시, 카운터 리셋
        if now - self.daily_window_start >= 86400:
            self.daily_window_start = now
            self.daily_count = 0

        # 하루 요청 한도 초과 시, 다음 날까지 대기
        if self.daily_count >= self.requests_per_day:
            sleep_time = 86400 - (now - self.daily_window_start)
            time.sleep(sleep_time)
            self.daily_window_start = time.time()
            self.daily_count = 0
            now = self.daily_window_start

        # 분당 제한 적용
        elapsed = now - self.last_call
        if elapsed < self.interval:
            time.sleep(self.interval - elapsed)

        self.last_call = time.time()
        self.daily_count += 1

# 전역으로 공유되는 rate limiter 인스턴스
global_rate_limiter = GlobalRateLimiter()

def rate_limiter(free_restriction: bool = True, requests_per_minute: int = 10, requests_per_day: int = 1000):
    """
    Gemini API 무료 티어 제한 관리 데코레이터 (글로벌 API 호출 제한 적용)
    - free_restriction=True 시 분당 requests_per_minute회, 하루 requests_per_day회 호출 제한을 글로벌하게 적용합니다.
    - 유료 플랜 사용 시 free_restriction=False로 설정하여 제한 없이 호출할 수 있습니다.
    """
    # 데코레이터가 호출될 때마다 전역 limiter의 설정을 업데이트할 수 있으나,
    # 모든 데코레이터가 동일한 설정을 사용하도록 보장해야 합니다.
    global_rate_limiter.free_restriction = free_restriction
    global_rate_limiter.requests_per_minute = requests_per_minute
    global_rate_limiter.requests_per_day = requests_per_day
    global_rate_limiter.interval = 60 / requests_per_minute

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 제한 없이 호출할 경우 바로 함수 실행
            if not global_rate_limiter.free_restriction:
                return func(*args, **kwargs)
            
            with global_rate_limiter.lock:
                global_rate_limiter.wait_if_needed()
            
            return func(*args, **kwargs)
        return wrapper
    return decorator

class GeminiChat:
    def __init__(self, model: str = "models/gemini-2.0-flash", api_key = None):
        from google import genai
        if api_key is None:
            api_key = os.getenv("GEMINI_API_KEY")
        if api_key is None:
            raise ValueError("OpenAI API key is not set via argument or environment variable.")


        self.model = model
        self.client = genai.Client(api_key=api_key)  # API 키 필수 입력

        # 요금 계산을 위한 요율
        self.cost_per_prompt_token = 0.15 / 1000000 if 'gpt-4o-mini' in model else 2.5 / 1000000
        self.cost_per_completion_token = 0.6 / 1000000 if 'gpt-4o-mini' in model else 10. / 1000000

        # 비용/토큰 정보를 저장할 변수
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.total_cost = 0.0

    @rate_limiter(free_restriction=True)
    def __call__(self, input_text):
        response = self.client.models.generate_content(
            model=self.model,
            contents=input_text
        )
        return response.text