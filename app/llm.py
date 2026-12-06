"""Thin wrapper around the LLM provider.

The rest of the app only depends on the `LLM` protocol, so the provider
(Groq today) can be swapped, and tests can use a fake without network calls.
"""

import json
from typing import Protocol


class LLMError(RuntimeError):
    """Raised when the LLM call fails or returns unusable output."""


class LLM(Protocol):
    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str: ...


class GroqLLM:
    def __init__(self, api_key: str, model: str):
        import groq  # imported lazily so tests don't need the SDK configured

        self._client = groq.Groq(api_key=api_key)
        self._model = model

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=0,  # legal answers should be deterministic
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                **kwargs,
            )
        except Exception as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        return response.choices[0].message.content or ""


def parse_json(raw: str) -> dict:
    """Parse model output as a JSON object or raise LLMError."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMError("The model did not return valid JSON.") from exc
    if not isinstance(data, dict):
        raise LLMError("The model returned JSON that is not an object.")
    return data
