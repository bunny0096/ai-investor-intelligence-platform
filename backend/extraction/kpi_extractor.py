"""KPI extraction from filing text via local Ollama (Phase 7).

Asks the local model to pull structured financial KPIs out of a filing slice
and parse the JSON tolerantly. The extractor is import-safe: the LLM client is
only constructed when `extract` is called (or injected for tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from llm.ollama_llm import OllamaLLMClient

_SYSTEM = (
    "You extract financial KPIs from SEC filing text. "
    "Return ONLY valid JSON matching the requested schema."
)


@dataclass
class KPI:
    metric_name: str
    value: float
    unit: str | None = None
    period: str | None = None
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "value": self.value,
            "unit": self.unit,
            "period": self.period,
            "confidence": self.confidence,
        }


class KPIRecord(BaseModel):
    """One extracted KPI as returned by the model."""

    metric_name: str
    value: float
    unit: str | None = None
    period: str | None = None
    confidence: float | None = None


class KPIPayload(BaseModel):
    """Phase 7 structured KPI extraction payload."""

    kpis: list[KPIRecord] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)


def _build_prompt(text: str, ticker: str | None) -> str:
    scope = f" for ticker {ticker}" if ticker else ""
    return (
        f"Extract the key financial KPIs{scope} from the following filing text. "
        "Focus on: Revenue, Net Income, Operating Cash Flow, Free Cash Flow, "
        "Total Debt, and Operating Margin.\n"
        'Return JSON: {"kpis":[{"metric_name","value","unit","period","confidence"}],'
        '"citations":["source chunk / page references"]}\n'
        f"\nFiling text:\n---\n{text}\n---\n"
    )


class KPIExtractor:
    """Extract KPIs from a text slice using a structured LLM call (local Ollama)."""

    def __init__(self, llm: OllamaLLMClient | None = None) -> None:
        self._llm = llm

    def extract(self, text: str, ticker: str | None = None) -> list[KPI]:
        llm = self._llm or OllamaLLMClient()
        payload = llm.generate_structured(
            _build_prompt(text, ticker), schema=KPIPayload, system=_SYSTEM
        )
        out: list[KPI] = []
        for item in payload.kpis:
            try:
                value = float(item.value)
            except (TypeError, ValueError):
                continue
            out.append(
                KPI(
                    metric_name=item.metric_name,
                    value=value,
                    unit=item.unit,
                    period=item.period,
                    confidence=item.confidence,
                )
            )
        return out
