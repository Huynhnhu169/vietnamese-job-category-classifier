from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


class ProviderError(RuntimeError): pass
class ProviderTimeout(ProviderError): pass


class GenerationProvider(Protocol):
    name: str
    model: str
    version: str
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


@dataclass
class MockProvider:
    responses: list[str]
    model: str = 'fixture'
    version: str = '1'
    name: str = "mock"

    def __post_init__(self): self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if not self.responses: raise ProviderError("Mock provider has no response")
        return self.responses.pop(0)


class OpenAICompatibleProvider:
    version = 'chat-completions-v1'
    """Minimal provider adapter; business logic depends only on GenerationProvider."""

    name = "openai-compatible"

    def __init__(self, base_url: str, api_key: str, model: str, timeout_seconds: float = 30, max_retries: int = 2):
        if not base_url or not api_key or not model: raise ValueError("Provider endpoint, key, and model are required")
        self.base_url, self._api_key, self.model = base_url.rstrip("/"), api_key, model
        self.timeout_seconds, self.max_retries = float(timeout_seconds), max(0, int(max_retries))

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        body = json.dumps({"model": self.model, "temperature": 0, "response_format": {"type": "json_object"}, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]}).encode("utf-8")
        request = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}, method="POST")
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                return str(payload["choices"][0]["message"]["content"])
            except (TimeoutError, socket.timeout) as error:
                if attempt == self.max_retries: raise ProviderTimeout("Generation provider timed out") from error
            except (urllib.error.URLError, urllib.error.HTTPError, KeyError, json.JSONDecodeError) as error:
                if attempt == self.max_retries: raise ProviderError("Generation provider request failed") from error
            time.sleep(min(0.25 * (2 ** attempt), 1.0))
        raise ProviderError("Generation provider failed")


def provider_from_environment(config: dict) -> GenerationProvider:
    kind = os.getenv("RAG_PROVIDER", config.get("provider", "openai_compatible"))
    if kind != "openai_compatible": raise ValueError(f"Unsupported RAG_PROVIDER: {kind}")
    return OpenAICompatibleProvider(
        os.getenv("RAG_API_BASE", ""), os.getenv("RAG_API_KEY", ""), os.getenv("RAG_MODEL", ""),
        float(os.getenv("RAG_TIMEOUT_SECONDS", config.get("timeout_seconds", 30))),
        int(os.getenv("RAG_MAX_RETRIES", config.get("max_retries", 2))),
    )
