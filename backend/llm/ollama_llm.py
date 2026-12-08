"""Local Ollama LLM wrapper.

All LLM chat, KPI extraction, and RAG synthesis runs against a local Ollama
server (``http://localhost:11434``) using the OpenAI-compatible endpoint
(``http://localhost:11434/v1``) and the local model (default ``qwen3.5:4b``).
Microsoft Azure is used only for SQL persistence, not for LLM calls.

Supports:

* ``generate_text`` / ``invoke`` - chat completion with optional system prompt,
  temperature, max tokens, and retry/backoff for transient rate-limit,
  timeout, and 5xx errors. When ``OLLAMA_DISABLE_THINKING`` is true,
  ``reasoning_effort="none"`` is sent to the OpenAI-compatible endpoint to
  suppress Qwen 3.5 thinking, and any residual ``think`` blocks are stripped
  from the output as a safety net.
* ``generate_structured`` / ``extract_json`` - reliable JSON / Pydantic-schema
  extraction (``response_format={"type": "json_object"}`` + validation) for
  KPI extraction and grounded RAG research.
* ``get_ollama_chat_llm`` - a factory for a LangChain chat model (``ChatOpenAI``
  pointed at the local Ollama OpenAI-compatible endpoint).

Configuration is read from the environment (``OLLAMA_*``). If the variables are
not already set, the repository-root and ``backend/`` ``.env`` files are loaded
(via ``python-dotenv``) using absolute paths derived from this module, so it
works regardless of the current working directory.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx
from openai import APIConnectionError, APIError, APIStatusError
from openai import APITimeoutError, OpenAI as _OpenAIClient, RateLimitError
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

__all__ = [
    "OllamaLLMClient",
    "OllamaLLMConfigError",
    "OllamaLLMRequestError",
    "OllamaUnavailableError",
    "KPIs",
    "get_ollama_chat_llm",
    "validate_ollama",
]

# Absolute locations so .env resolution is independent of the CWD.
_BACKEND_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _BACKEND_DIR.parent

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_LLM_BASE_URL = "http://localhost:11434/v1"
DEFAULT_LLM_MODEL = "qwen3.5:4b"
DEFAULT_API_KEY = "ollama"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 1024
DEFAULT_DISABLE_THINKING = True

_DEFAULT_MAX_RETRIES = 3
_BASE_RETRY_DELAY = 1.5  # seconds
_MAX_RETRY_DELAY = 30.0  # seconds

_THINK_BLOCK_RE = re.compile(r"<" + "think" + r">.*?</" + "think" + r">", re.DOTALL)
_DANGLING_THINK_OPEN_RE = re.compile(r"<" + "think" + r">")


class OllamaLLMConfigError(RuntimeError):
    """Required Ollama configuration is missing or malformed.

    Messages intentionally reference variable names only, never secret values.
    """


class OllamaLLMRequestError(RuntimeError):
    """The Ollama LLM request failed after all retries were exhausted."""


class OllamaUnavailableError(RuntimeError):
    """The local Ollama server is stopped or the model is not pulled."""


class KPIs(BaseModel):
    """Phase 7 KPI payload: financial metrics plus citations."""

    revenue: float | None = Field(default=None, description="Total revenue")
    net_income: float | None = Field(default=None, description="Net income")
    operating_cash_flow: float | None = Field(
        default=None, description="Operating cash flow"
    )
    free_cash_flow: float | None = Field(default=None, description="Free cash flow")
    total_debt: float | None = Field(default=None, description="Total debt")
    operating_margin: float | None = Field(
        default=None, description="Operating margin (0-100 or 0-1)"
    )
    citations: list[str] = Field(
        default_factory=list, description="Source chunks / page references"
    )


def _load_env_files() -> None:
    """Load repository-root and backend ``.env`` files without overriding vars."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is a project dependency
        return
    for candidate in (_REPO_ROOT / ".env", _BACKEND_DIR / ".env"):
        if candidate.is_file():
            # Default load_dotenv() does not override existing environment
            # variables, so explicit OS env / Docker env_file values win.
            load_dotenv(candidate)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value else default


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_base_url() -> tuple[str, str]:
    """Return ``(native base URL, OpenAI-compatible LLM base URL)``."""
    base_url = _env("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    llm_base_url = _env("OLLAMA_LLM_BASE_URL")
    if not llm_base_url:
        # Derive the OpenAI-compatible endpoint from the native base URL so a
        # remote Ollama host works too.
        llm_base_url = f"{base_url}/v1"
    return base_url, llm_base_url.rstrip("/")


def validate_ollama(
    base_url: str | None = None,
    model: str | None = None,
    timeout: float = 5.0,
) -> list[str]:
    """Confirm Ollama is reachable and ``model`` is available.

    Uses the native ``GET {base_url}/api/tags`` endpoint. Raises
    :class:`OllamaUnavailableError` with actionable remediation if the server
    is stopped or the model has not been pulled.

    Returns the list of available model names on success.
    """
    _load_env_files()
    native_base = (base_url or _env("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)).rstrip("/")
    expected_model = model or _env("OLLAMA_LLM_MODEL", DEFAULT_LLM_MODEL)

    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(f"{native_base}/api/tags")
            response.raise_for_status()
    except httpx.HTTPError as exc:
        raise OllamaUnavailableError(
            "Could not reach the local Ollama server at "
            f"{native_base}/api/tags ({exc.__class__.__name__}). "
            "Is Ollama running? Start it with `ollama serve` "
            f"(or set OLLAMA_BASE_URL). If it is installed via Homebrew, try "
            "`brew services start ollama`."
        ) from exc

    available = [m.get("name") for m in response.json().get("models", [])]
    if not _model_available(available, expected_model):
        raise OllamaUnavailableError(
            f"Ollama is reachable at {native_base}, but model "
            f"'{expected_model}' is not pulled. Available: {available or 'none'}. "
            f"Pull it with `ollama pull {expected_model}` or set OLLAMA_LLM_MODEL "
            "to one of the available models."
        )
    return available


def _model_available(available: list[str], model: str) -> bool:
    """True when ``model`` is pulled, tolerating Ollama ``name:tag`` suffixes."""
    return any(name == model or name.startswith(f"{model}:") for name in available)


class OllamaLLMClient:
    """Reusable local Ollama wrapper with text, structured, and LangChain support."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        llm_base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        disable_thinking: bool | None = None,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        timeout: float | None = None,
        validate: bool = True,
    ) -> None:
        _load_env_files()

        if base_url:
            self.base_url = base_url.rstrip("/")
            if llm_base_url:
                self.llm_base_url = llm_base_url.rstrip("/")
            else:
                self.llm_base_url = f"{self.base_url}/v1"
        else:
            self.base_url, env_llm_base_url = _env_base_url()
            self.llm_base_url = (llm_base_url or env_llm_base_url).rstrip("/")
        self.model = model or _env("OLLAMA_LLM_MODEL", DEFAULT_LLM_MODEL)
        self.api_key = api_key or _env("OLLAMA_API_KEY", DEFAULT_API_KEY)
        if temperature is not None:
            self.temperature = float(temperature)
        else:
            self.temperature = float(_env("OLLAMA_LLM_TEMPERATURE", str(DEFAULT_TEMPERATURE)))
        if max_tokens is not None:
            self.max_tokens = int(max_tokens)
        else:
            self.max_tokens = int(_env("OLLAMA_LLM_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))
        if disable_thinking is not None:
            self.disable_thinking = bool(disable_thinking)
        else:
            self.disable_thinking = _parse_bool(
                _env("OLLAMA_DISABLE_THINKING", "true"), DEFAULT_DISABLE_THINKING
            )
        self.max_retries = max(0, int(max_retries))

        if not self.base_url.startswith(("http://", "https://")):
            raise OllamaLLMConfigError(
                "OLLAMA_BASE_URL must be a full URL, e.g. http://localhost:11434."
            )

        # All retry behavior is handled explicitly in _create_with_retries,
        # so the SDK-level retry is disabled to keep a single source of truth.
        self._client = _OpenAIClient(
            base_url=self.llm_base_url,
            api_key=self.api_key,
            max_retries=0,
            timeout=timeout,
        )

        if validate:
            self.verify_connection()

    # -- validation --------------------------------------------------------
    def verify_connection(self, timeout: float = 5.0) -> None:
        """Raise ``OllamaUnavailableError`` if Ollama is stopped or the model is missing."""
        validate_ollama(base_url=self.base_url, model=self.model, timeout=timeout)

    # -- low-level request with retries -----------------------------------
    def _create_with_retries(
        self,
        create_kwargs: dict[str, Any],
        *,
        support_json_response_format: bool = True,
    ) -> Any:
        attempts = max(1, self.max_retries)
        last_error: APIError | None = None
        kwargs = dict(create_kwargs)
        for attempt in range(1, attempts + 1):
            try:
                return self._client.chat.completions.create(**kwargs)
            except (RateLimitError, APITimeoutError, APIConnectionError, APIStatusError) as err:
                last_error = err
                # Ollama's OpenAI-compatible endpoint may reject json_object
                # response_format; drop it once and retry with prompt-only JSON.
                if (
                    isinstance(err, APIStatusError)
                    and err.status_code == 400
                    and "response_format" in kwargs
                    and support_json_response_format
                ):
                    kwargs = {k: v for k, v in kwargs.items() if k != "response_format"}
                    logger.warning(
                        "Ollama rejected response_format; retrying without it."
                    )
                    continue
                if not _is_retryable(err) or attempt >= attempts:
                    break
                delay = _retry_delay(err, attempt)
                logger.warning(
                    "Ollama LLM transient error (%s) on attempt %d/%d; retrying in %.2fs.",
                    type(err).__name__,
                    attempt,
                    attempts,
                    delay,
                )
                time.sleep(delay)
        raise OllamaLLMRequestError(
            f"Ollama LLM request failed after {attempts} attempt(s)."
        ) from last_error

    def _thinking_extras(self) -> dict[str, Any]:
        """Extra body fields that suppress Qwen 3.5 thinking blocks."""
        if self.disable_thinking:
            # Ollama's OpenAI-compatible /v1/chat/completions endpoint uses
            # reasoning_effort to disable thinking models.
            return {"reasoning_effort": "none"}
        return {}

    @staticmethod
    def _strip_thinking_blocks(text: str) -> str:
        """Safety net: remove any residual thinking blocks from the output."""
        text = _THINK_BLOCK_RE.sub("", text or "")
        text = _DANGLING_THINK_OPEN_RE.sub("", text)
        return text.strip()

    # -- text generation ---------------------------------------------------
    def _chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = self.max_tokens
        extras = self._thinking_extras()
        if extras:
            kwargs["extra_body"] = extras

        response = self._create_with_retries(kwargs)
        return self._strip_thinking_blocks(_content_of(response))

    def generate_text(
        self,
        user_prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        """Run a chat completion and return the assistant's text."""
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_prompt})
        return self._chat(messages, temperature=temperature, max_tokens=max_tokens, model=model)

    def invoke(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        """Run a chat completion for a prompt + optional system prompt and return text."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self._chat(messages, temperature=temperature, max_tokens=max_tokens, model=model)

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Alias of :meth:`generate_text` preserved for existing pipeline callers."""
        return self.generate_text(
            prompt, system=system, temperature=temperature, max_tokens=max_tokens
        )

    # -- structured / JSON extraction ------------------------------------
    def generate_structured(
        self,
        user_prompt: str,
        *,
        schema: type[BaseModel] | dict[str, Any] | None = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> Any:
        """Elicit a JSON object and validate it against ``schema``.

        ``schema`` may be a Pydantic model class (returns a validated instance)
        or a JSON-Schema dict (returns the parsed dict). Uses
        ``response_format={"type": "json_object"}`` plus a schema hint in the
        prompt, then validates for reliable typed output.
        """
        system_prompt = system or "Return ONLY a single valid JSON object with no prose."
        if schema is not None:
            system_prompt = _append_schema_hint(system_prompt, schema)

        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature if temperature is None else temperature,
            "response_format": {"type": "json_object"},
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = self.max_tokens
        extras = self._thinking_extras()
        if extras:
            kwargs["extra_body"] = extras

        response = self._create_with_retries(kwargs)
        data = _loads_lenient(self._strip_thinking_blocks(_content_of(response)))

        if schema is not None and not isinstance(schema, dict):
            if issubclass(schema, BaseModel):
                return schema.model_validate(data)
        return data

    def extract_json(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        system_prompt: str | None = None,
    ) -> Any:
        """Run a prompt, parse JSON, and validate against ``schema`` when given."""
        return self.generate_structured(
            prompt, schema=schema, system=system_prompt, temperature=0.0
        )

    # -- LangChain factory -----------------------------------------------
    @classmethod
    def get_ollama_chat_llm(
        cls,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        **overrides: Any,
    ) -> "Any":
        """Build a LangChain chat model from the same local Ollama config."""
        return get_ollama_chat_llm(
            temperature=temperature, max_tokens=max_tokens, model=model, **overrides
        )


def get_ollama_chat_llm(
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    **overrides: Any,
) -> "Any":
    """Return a configured LangChain chat model pointing at local Ollama.

    Uses ``langchain_openai.ChatOpenAI`` aimed at the Ollama OpenAI-compatible
    endpoint (``OLLAMA_LLM_BASE_URL``, default
    ``http://localhost:11434/v1``), so LangChain chains and the direct SDK
    client share one configuration source.
    """
    from langchain_openai import ChatOpenAI

    _load_env_files()
    if temperature is None:
        temperature = float(_env("OLLAMA_LLM_TEMPERATURE", str(DEFAULT_TEMPERATURE)))
    if max_tokens is None:
        max_tokens = int(_env("OLLAMA_LLM_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))

    _, llm_base_url = _env_base_url()
    if base_url:
        llm_base_url = base_url.rstrip("/")

    kwargs: dict[str, Any] = {
        "model": model or _env("OLLAMA_LLM_MODEL", DEFAULT_LLM_MODEL),
        "base_url": llm_base_url,
        "api_key": api_key or _env("OLLAMA_API_KEY", DEFAULT_API_KEY),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    kwargs.update(overrides)
    return ChatOpenAI(**kwargs)


# -- helpers --------------------------------------------------------------
def _content_of(response: Any) -> str:
    """Extract the assistant message content from a chat completion response."""
    if not response.choices:
        return ""
    message = response.choices[0].message
    content = getattr(message, "content", None)
    return (content or "").strip()


def _loads_lenient(raw: str) -> dict[str, Any]:
    """Parse JSON, tolerating code fences and surrounding prose."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _append_schema_hint(system_prompt: str, schema: Any) -> str:
    """Embed the target schema into the system prompt as a JSON example contract."""
    if isinstance(schema, dict):
        schema_json = json.dumps(schema, indent=2)
    elif issubclass(schema, BaseModel):
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
    else:
        schema_json = json.dumps({"type": "object"}, indent=2)
    return (
        f"{system_prompt}\n\nThe JSON object you return MUST match this schema:\n{schema_json}"
    )


def _is_retryable(err: APIError) -> bool:
    """Return True only for transient errors (rate limits, timeouts, 5xx)."""
    if isinstance(err, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(err, APIStatusError):
        # 5xx are transient; 4xx (auth, bad request, etc.) are not.
        return err.status_code >= 500
    return False


def _retry_delay(err: APIError, attempt: int) -> float:
    """Compute a backoff delay, honoring Retry-After when the server provides it."""
    retry_after: float | None = None
    response = getattr(err, "response", None)
    if response is not None:
        try:
            header = response.headers.get("retry-after") or response.headers.get("Retry-After")
            if header:
                retry_after = float(header)
        except (AttributeError, TypeError, ValueError):
            retry_after = None

    if retry_after is not None and retry_after > 0:
        return min(retry_after, _MAX_RETRY_DELAY)

    backoff = _BASE_RETRY_DELAY * (2 ** (attempt - 1))
    jitter = random.uniform(0, 0.5)
    return min(backoff + jitter, _MAX_RETRY_DELAY)
