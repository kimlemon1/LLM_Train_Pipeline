from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Type


def _clean(text: Optional[str]) -> str:
    """Normalize optional text values coming from the dataset."""
    return (text or "").strip()


class BaseChatFormatter:
    """Interface for turning system/user prompts into chat-style messages."""

    family: str = "default"

    def format(self, system_prompt: Optional[str], user_prompt: Optional[str]) -> List[Dict[str, str]]:
        raise NotImplementedError


@dataclass
class DefaultChatFormatter(BaseChatFormatter):
    """Standard OpenAI/Qwen-style formatter that keeps the system role."""

    family: str = "default"

    def format(self, system_prompt: Optional[str], user_prompt: Optional[str]) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        sys_prompt = _clean(system_prompt)
        usr_prompt = _clean(user_prompt)
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": usr_prompt})
        return messages


@dataclass
class QwenChatFormatter(DefaultChatFormatter):
    """Qwen follows the vanilla system/user structure, so reuse the default implementation."""

    family: str = "qwen"


@dataclass
class GPTChatFormatter(DefaultChatFormatter):
    """GPT-style chat templates (e.g., GPT-OSS) also mirror the default layout."""

    family: str = "gpt"


@dataclass
class GemmaChatFormatter(BaseChatFormatter):
    """
    Gemma chat templates only support ``user``/``model`` roles.
    Fuse the system prompt into the user message so ``apply_chat_template`` does not raise.
    """

    family: str = "gemma"

    def format(self, system_prompt: Optional[str], user_prompt: Optional[str]) -> List[Dict[str, str]]:
        sys_prompt = _clean(system_prompt)
        usr_prompt = _clean(user_prompt)
        if sys_prompt:
            combined = f"{sys_prompt}\n\n{usr_prompt}".strip()
        else:
            combined = usr_prompt
        return [{"role": "user", "content": combined}]


class ChatFormatterFactory:
    """Resolve a formatter either explicitly or by inspecting the model identifier."""

    _REGISTRY: Dict[str, Type[BaseChatFormatter]] = {
        DefaultChatFormatter.family: DefaultChatFormatter,
        QwenChatFormatter.family: QwenChatFormatter,
        GemmaChatFormatter.family: GemmaChatFormatter,
        GPTChatFormatter.family: GPTChatFormatter,
    }

    _AUTO_RULES: List[tuple[str, str]] = [
        ("qwen", QwenChatFormatter.family),
        ("gemma", GemmaChatFormatter.family),
        ("gpt", GPTChatFormatter.family),
    ]

    @classmethod
    def supported_families(cls) -> List[str]:
        return sorted(cls._REGISTRY.keys())

    @classmethod
    def _detect_family(cls, model_id: str) -> str:
        normalized = (model_id or "").lower()
        for keyword, family in cls._AUTO_RULES:
            if keyword in normalized:
                return family
        return DefaultChatFormatter.family

    @classmethod
    def get_formatter(cls, model_id: str, override: Optional[str] = None) -> BaseChatFormatter:
        key = (override or "auto").lower()
        if key == "auto":
            key = cls._detect_family(model_id)
        formatter_cls = cls._REGISTRY.get(key)
        if formatter_cls is None:
            raise ValueError(
                f"Unknown chat template family '{override}'. "
                f"Supported values: {', '.join(cls.supported_families())} or 'auto'."
            )
        return formatter_cls()


__all__ = [
    "BaseChatFormatter",
    "ChatFormatterFactory",
    "DefaultChatFormatter",
    "GemmaChatFormatter",
    "GPTChatFormatter",
    "QwenChatFormatter",
]
