"""Azure OpenAI client for LLM and structured extraction (Phase 7).

A thin wrapper over the OpenAI SDK's Azure client. Config is read from the
environment; the client is constructed in the constructor so this module has
no import-time side effects.
"""

from __future__ import annotations

import json
import os
from typing import Any

from openai import AzureOpenAI as _AzureOpenAIClient


class AzureOpenAI:
    """Minimal Azure OpenAI helper with chat + tolerant JSON extraction."""

    def __init__(
        self,
        api_version: str | None = None,
        deployment: str | None = None,
    ) -> None:
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        key = os.getenv("AZURE_OPENAI_API_KEY")
        if not endpoint or not key:
            raise RuntimeError(
                "AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY must be set"
            )
        self._client = _AzureOpenAIClient(
            azure_endpoint=endpoint,
            api_key=key,
            api_version=api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
        )
        self._deployment = deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = self._client.chat.completions.create(
            model=self._deployment,
            messages=messages,
            temperature=temperature,
        )
        return (response.choices[0].message.content or "").strip()

    def extract_json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        """Run a prompt and parse the model's JSON output tolerantly."""
        return _loads_lenient(self.complete(prompt, system=system, temperature=0.0))


def _loads_lenient(raw: str) -> dict[str, Any]:
    """Parse JSON, tolerating code fences and surrounding prose."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(raw[start : end + 1])
        raise
