import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

from app.schemas import AnalysisRequest, AnalysisResponse
from app.agent import build_agent
from app import market, valuation

app = FastAPI(title="agentic_trader")

_STATIC_DIR = Path(__file__).resolve().parent / "static"

AGENT_TOOL_NAMES = frozenset(
    {"math_analyst", "news_searcher", "price_analyst", "economics_theorist"}
)


@app.get("/", response_class=HTMLResponse)
async def root():
    return (_STATIC_DIR / "index.html").read_text()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/stock/{ticker}")
def stock(ticker: str):
    """Stock details, technical indicators and the 5 latest news items, for the dashboard."""
    ticker = ticker.strip().upper()
    if not ticker or len(ticker) > 12:
        raise HTTPException(status_code=400, detail="Invalid ticker")
    details = market.get_details(ticker)
    if "error" in details:
        raise HTTPException(status_code=404, detail=details["error"])
    return {
        "details": details,
        "indicators": market.get_indicators(ticker),
        "news": market.get_news(ticker, 5),
    }


@app.get("/api/history/{ticker}")
def history(ticker: str, range: str = "6M"):
    """OHLCV bars plus SMA 20/50/200 for the price chart."""
    ticker = ticker.strip().upper()
    if not ticker or len(ticker) > 12:
        raise HTTPException(status_code=400, detail="Invalid ticker")
    result = market.get_history(ticker, range)
    if "error" in result:
        status = 400 if result["error"].startswith("Unknown range") else 404
        raise HTTPException(status_code=status, detail=result["error"])
    return result


@app.get("/api/valuation/{ticker}")
def fair_value(ticker: str):
    """Fair value check: DCF scenarios, Graham value, ratios and the math agent's steps."""
    ticker = ticker.strip().upper()
    if not ticker or len(ticker) > 12:
        raise HTTPException(status_code=400, detail="Invalid ticker")
    result = valuation.get_valuation(ticker)
    if "error" in result and "price" not in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze(req: AnalysisRequest):
    try:
        executor = await build_agent(req.scenario)
        result = await executor.ainvoke(req.payload())
        output = result.get("output", "No answer generated")
        return AnalysisResponse(ticker=req.ticker.upper(), answer=output)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/analyze/stream")
async def analyze_stream(req: AnalysisRequest):
    executor = await build_agent(req.scenario)

    async def event_generator():
        depth = 0
        try:
            async for event in executor.astream_events(req.payload()):
                kind = event.get("event")

                if kind == "on_tool_start" and event.get("name") in AGENT_TOOL_NAMES:
                    depth += 1
                    yield _sse({"type": "status", "agent": event["name"]})

                elif kind == "on_tool_end" and event.get("name") in AGENT_TOOL_NAMES:
                    yield _sse({"type": "status_done", "agent": event["name"]})
                    depth -= 1

                elif kind == "on_chat_model_stream" and depth == 0:
                    chunk = event.get("data", {}).get("chunk")
                    if chunk is not None:
                        text = getattr(chunk, "content", "")
                        if text:
                            yield _sse({"type": "token", "content": text})

            yield _sse({"type": "done"})
        except Exception as exc:
            yield _sse({"type": "error", "message": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"
