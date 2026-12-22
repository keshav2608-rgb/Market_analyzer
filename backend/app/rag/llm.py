"""Provider-independent LLM interface (Ollama default + optional OpenAI-compatible HTTP)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx

ABSTAIN_MESSAGE = "Not found in the available articles."


class LLMUnavailableError(RuntimeError):
    """Raised when the configured LLM backend cannot be reached or is not configured."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMClient(Protocol):
    provider: str
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse: ...


class OllamaClient:
    """Ollama REST client (local server default; optional Bearer key for https://ollama.com)."""

    provider = "ollama"

    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        *,
        base_url: str = "http://localhost:11434",
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds

    def _headers(self) -> dict[str, str]:
        if self._api_key:
            return {"Authorization": f"Bearer {self._api_key}"}
        return {}

    def is_available(self) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/api/tags", headers=self._headers(), timeout=2.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        try:
            r = httpx.get(f"{self.base_url}/api/tags", headers=self._headers(), timeout=5.0)
            r.raise_for_status()
            data = r.json()
            return [str(m["name"]) for m in data.get("models", []) if "name" in m]
        except httpx.HTTPError:
            return []

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                headers=self._headers(),
                json={
                    "model": self.model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "options": {"temperature": 0.0},
                },
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("message", {}).get("content") or "").strip()
            return LLMResponse(
                text=text,
                model=self.model,
                provider=self.provider,
                prompt_tokens=data.get("prompt_eval_count"),
                completion_tokens=data.get("eval_count"),
            )
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(
                f"Ollama unreachable at {self.base_url}: {type(exc).__name__}: {exc}"
            ) from exc


class OpenAICompatibleClient:
    """Optional cloud/local OpenAI-compatible chat completions adapter (env-configured)."""

    provider = "openai_compatible"

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 60.0,
    ) -> None:
        if not api_key:
            raise LLMUnavailableError("API key is required for OpenAICompatibleClient")
        self.model = model
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            return LLMResponse(
                text=str(choice or "").strip(),
                model=self.model,
                provider=self.provider,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
            )
        except (httpx.HTTPError, KeyError, IndexError) as exc:
            raise LLMUnavailableError(
                f"LLM endpoint error ({self.base_url}): {type(exc).__name__}"
            ) from exc
