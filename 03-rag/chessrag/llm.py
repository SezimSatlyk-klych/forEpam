"""LLM client for DIAL / OpenAI chat completions."""

from __future__ import annotations

from collections.abc import Iterator

from .config import Settings, make_openai_client


class LLMClient:
    def __init__(self, settings: Settings, client=None, temperature: float = 0.2, max_tokens: int = 900):
        self.model = settings.chat_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = client or make_openai_client(settings)

    def chat(self, messages: list[dict]) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""

    def stream(self, messages: list[dict]) -> Iterator[str]:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
