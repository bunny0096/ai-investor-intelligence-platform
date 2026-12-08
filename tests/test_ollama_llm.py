"""Tests for backend.llm.ollama_llm.

Unit tests inject a fake OpenAI client so no network / credentials are needed.
A live smoke test runs only when a local Ollama server with the configured
model is reachable.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import APIStatusError, RateLimitError
from pydantic import BaseModel

import backend.llm.ollama_llm as m
from backend.llm.ollama_llm import (
    OllamaLLMClient,
    OllamaLLMConfigError,
    OllamaLLMRequestError,
    OllamaUnavailableError,
    get_ollama_chat_llm,
)


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
class FakeCompletions:
    def __init__(self, owner: "FakeClient") -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> Any:
        self._owner.calls.append(kwargs)
        return self._owner.respond(kwargs)


class FakeClient:
    """Stands in for openai.OpenAI pointed at Ollama with a transient-failure path."""

    def __init__(
        self,
        successes: list[Any],
        transient_first: int = 0,
        transient: Any | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._successes = list(successes)
        self._transient_first = transient_first
        self._transient = transient
        self._success_idx = 0

    def respond(self, kwargs: dict[str, Any]) -> Any:
        index = len(self.calls) - 1
        if self._transient is not None and index < self._transient_first:
            raise self._transient
        out = self._successes[min(self._success_idx, len(self._successes) - 1)]
        self._success_idx += 1
        return out


def _success(content: str) -> Any:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _transient_error(status_code: int = 429) -> RateLimitError | APIStatusError:
    request = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    if status_code == 429:
        return RateLimitError(message="rate limited", response=response, body=None)
    return APIStatusError(message=f"error {status_code}", response=response, body=None)


def _make_client(successes: list[Any], transient_first: int = 0, transient=None, **ctor: Any) -> OllamaLLMClient:
    base = dict(
        base_url="http://localhost:11434",
        llm_base_url="http://localhost:11434/v1",
        model="qwen3.5:4b",
        api_key="ollama",
        validate=False,
    )
    base.update(ctor)
    client = OllamaLLMClient(**base)
    fake = FakeClient(successes, transient_first=transient_first, transient=transient)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(fake)))
    client._fake = fake  # type: ignore[attr-defined]
    return client


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(m, "_BASE_RETRY_DELAY", 0.0)
    monkeypatch.setattr(m, "_MAX_RETRY_DELAY", 0.0)


class TestConfigValidation:
    def test_bad_base_url_rejected(self):
        with pytest.raises(OllamaLLMConfigError):
            OllamaLLMClient(base_url="not-a-url", llm_base_url="http://localhost:11434/v1")

    def test_defaults_apply(self, monkeypatch):
        for var in (
            "OLLAMA_BASE_URL",
            "OLLAMA_LLM_BASE_URL",
            "OLLAMA_LLM_MODEL",
            "OLLAMA_API_KEY",
            "OLLAMA_LLM_TEMPERATURE",
            "OLLAMA_LLM_MAX_TOKENS",
            "OLLAMA_DISABLE_THINKING",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(m, "_load_env_files", lambda: None)
        client = OllamaLLMClient(validate=False)
        assert client.base_url == "http://localhost:11434"
        assert client.llm_base_url == "http://localhost:11434/v1"
        assert client.model == "qwen3.5:4b"
        assert client.disable_thinking is True
        assert client.temperature == 0.1
        assert client.max_tokens == 1024


class TestGenerateText:
    def test_generate_text_builds_messages_and_returns_content(self):
        client = _make_client([_success("hello world")])
        out = client.generate_text("Say hi", system="Be brief", temperature=0.2, max_tokens=5)
        assert out == "hello world"
        kwargs = client._fake.calls[0]  # type: ignore[attr-defined]
        assert kwargs["model"] == "qwen3.5:4b"
        assert kwargs["temperature"] == 0.2
        assert kwargs["max_tokens"] == 5
        assert [msg["role"] for msg in kwargs["messages"]] == ["system", "user"]
        assert kwargs["extra_body"] == {"reasoning_effort": "none"}  # thinking disabled by default

    def test_invoke_with_system_prompt(self):
        client = _make_client([_success("ok")])
        assert client.invoke("ping", system_prompt="s") == "ok"

    def test_thinking_blocks_are_stripped(self):
        thinking_open = "<" + "think" + ">"
        thinking_close = "</" + "think" + ">"
        content = thinking_open + "let me think" + thinking_close + "ok"
        client = _make_client([_success(content)])
        assert client.generate_text("hi") == "ok"

    def test_dangling_open_thinking_tag_is_stripped(self):
        thinking_open = "<" + "think" + ">"
        content = thinking_open + "truncated thinking"  # cut off by max_tokens, no closing tag
        client = _make_client([_success(content)])
        assert client.generate_text("hi") == "truncated thinking"

    def test_complete_alias_backward_compatible(self):
        client = _make_client([_success("legacy")])
        assert client.complete("x", system="s") == "legacy"


class TestStructured:
    class KPI(BaseModel):
        revenue: float
        net_income: float
        operating_margin: float

    def test_generate_structured_returns_pydantic_instance(self):
        payload = '{"revenue": 1.0, "net_income": 0.2, "operating_margin": 0.25}'
        client = _make_client([_success(payload)])
        result = client.generate_structured("Extract KPIs", schema=self.KPI)
        assert isinstance(result, self.KPI)
        assert result.revenue == 1.0
        assert client._fake.calls[0]["response_format"] == {"type": "json_object"}  # type: ignore[attr-defined]

    def test_extract_json_lenient_parsing(self):
        client = _make_client([_success('noise\n{"a": 1} trailing')])
        assert client.extract_json("give json") == {"a": 1}

    def test_extract_json_with_schema(self):
        client = _make_client([_success('{"revenue": 5.0, "net_income": 1.0, "operating_margin": 0.2}')])
        out = client.extract_json("give json", schema=self.KPI, system_prompt="sys")
        assert isinstance(out, self.KPI)
        assert out.revenue == 5.0


class TestRetries:
    def test_transient_then_success(self):
        client = _make_client(
            [_success("recovered")],
            transient_first=1,
            transient=_transient_error(429),
            max_retries=3,
        )
        assert client.generate_text("hi") == "recovered"
        assert len(client._fake.calls) == 2  # type: ignore[attr-defined]

    def test_transient_exhausts_retries(self):
        client = _make_client(
            [],
            transient_first=99,
            transient=_transient_error(429),
            max_retries=2,
        )
        with pytest.raises(OllamaLLMRequestError):
            client.generate_text("hi")
        assert len(client._fake.calls) == 2  # type: ignore[attr-defined]

    def test_non_retryable_4xx_raises_immediately(self):
        client = _make_client(
            [],
            transient_first=99,
            transient=_transient_error(401),
            max_retries=3,
        )
        with pytest.raises(OllamaLLMRequestError):
            client.generate_text("hi")
        assert len(client._fake.calls) == 1  # type: ignore[attr-defined]  # no retries on 4xx


def _make_tags_response(models: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        json=lambda: {"models": [{"name": n} for n in models]},
        raise_for_status=lambda: None,
    )


class TestValidateOllama:
    def test_missing_model_raises_actionable_error(self, monkeypatch):
        monkeypatch.setattr(m.httpx.Client, "get", lambda client_self, url: _make_tags_response([]))
        with pytest.raises(OllamaUnavailableError) as excinfo:
            m.validate_ollama(base_url="http://localhost:11434", model="qwen3.5:4b")
        assert "ollama pull" in str(excinfo.value)

    def test_unreachable_server_raises(self, monkeypatch):
        def _boom(client_self, url):
            raise httpx.ConnectError("connection refused")

        monkeypatch.setattr(m.httpx.Client, "get", _boom)
        with pytest.raises(OllamaUnavailableError) as excinfo:
            m.validate_ollama(base_url="http://localhost:11434", model="qwen3.5:4b")
        assert "ollama serve" in str(excinfo.value)

    def test_happy_path_returns_models(self, monkeypatch):
        monkeypatch.setattr(
            m.httpx.Client, "get", lambda client_self, url: _make_tags_response(["qwen3.5:4b"])
        )
        assert m.validate_ollama(base_url="http://localhost:11434", model="qwen3.5:4b") == [
            "qwen3.5:4b"
        ]


def test_get_ollama_chat_llm_uses_config(monkeypatch):
    monkeypatch.setenv("OLLAMA_LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("OLLAMA_LLM_MODEL", "qwen3.5:4b")
    monkeypatch.setenv("OLLAMA_API_KEY", "ollama")
    llm = get_ollama_chat_llm(temperature=0.1)
    from langchain_openai import ChatOpenAI

    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "qwen3.5:4b"
    assert llm.openai_api_base == "http://localhost:11434/v1"
    assert llm.temperature == 0.1


# ---------------------------------------------------------------------------
# Live smoke tests (skipped unless a local Ollama server is reachable)
# ---------------------------------------------------------------------------
def _ollama_reachable() -> bool:
    m._load_env_files()
    try:
        m.validate_ollama(timeout=3.0)
    except OllamaUnavailableError:
        return False
    return True


@pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Local Ollama server with OLLAMA_LLM_MODEL not reachable",
)
def test_live_generate_text():
    client = OllamaLLMClient(max_retries=2)
    out = client.generate_text("Reply with the single word: OK", max_tokens=32)
    assert "OK" in out.upper()


@pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Local Ollama server with OLLAMA_LLM_MODEL not reachable",
)
def test_live_generate_structured():
    client = OllamaLLMClient(max_retries=2)

    class Pay(BaseModel):
        answer: str
        confidence: float

    result = client.generate_structured(
        "Return JSON with keys answer and confidence (0-1).",
        schema=Pay,
        temperature=0.0,
        max_tokens=128,
    )
    assert isinstance(result, Pay)
    assert 0.0 <= result.confidence <= 1.0
