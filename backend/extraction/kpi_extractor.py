"""KPI extraction from filing text via Azure OpenAI (Phase 7).

Asks the model to pull structured financial KPIs out of a filing slice and
parse the JSON tolerantly. The extractor is import-safe: the LLM client is
only constructed when `extract` is called (or injected for tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm.azure_openai import AzureOpenAI

_SYSTEM = (
    "You extract financial KPIs from SEC filing text. "
    "Return ONLY valid JSON matching the requested schema."
)

_KPI_KEYS = ("metric_name", "value", "unit", "period", "confidence")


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


def _build_prompt(text: str, ticker: str | None) -> str:
    scope = f" for ticker {ticker}" if ticker else ""
    return (
        f"Extract the key financial KPIs{scope} from the following filing text.\n"
        'Return JSON: {"kpis":[{"metric_name","value","unit","period","confidence"}]}\n'
        f"\nFiling text:\n---\n{text}\n---\n"
    )


class KPIExtractor:
    """Extract KPIs from a text slice using a structured LLM call."""

    def __init__(self, llm: AzureOpenAI | None = None) -> None:
        self._llm = llm

    def extract(self, text: str, ticker: str | None = None) -> list[KPI]:
        llm = self._llm or AzureOpenAI()
        payload = llm.extract_json(_build_prompt(text, ticker), system=_SYSTEM)
        out: list[KPI] = []
        for item in payload.get("kpis", []):
            if not isinstance(item, dict):
                continue
            try:
                value = float(item.get("value", 0.0))
            except (TypeError, ValueError):
                continue
            out.append(
                KPI(
                    metric_name=str(item.get("metric_name", "")),
                    value=value,
                    unit=item.get("unit"),
                    period=item.get("period"),
                    confidence=item.get("confidence"),
                )
            )
        return out
