from typing import Literal, Optional

from pydantic import BaseModel

DEFAULT_QUESTIONS = {
    "analysis": "Should I buy this stock?",
    "valuation": "Is this stock cheap or expensive compared with its fair value?",
}


class AnalysisRequest(BaseModel):
    ticker: str
    question: Optional[str] = None
    # analysis: Buy / Hold / Avoid from news and indicators.
    # valuation: fair value check (DCF, Graham, ratios) run by the math agent.
    scenario: Literal["analysis", "valuation"] = "analysis"

    def payload(self) -> dict:
        return {
            "ticker": self.ticker.strip().upper(),
            "question": (self.question or "").strip() or DEFAULT_QUESTIONS[self.scenario],
            "scenario": self.scenario,
        }


class AnalysisResponse(BaseModel):
    ticker: str
    answer: str
