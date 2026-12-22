"""Offline analyst: no LLM or API key needed.

Two scenarios, each written as two paragraphs:
- analysis: describes the stock, then decides Buy / Hold / Avoid from news and
  indicators (data from app.market).
- valuation: explains the method, then gives the fair value and an Undervalued /
  Fairly valued / Overvalued verdict (calculated by the math agent's tools in
  app.valuation).
It emits the same event shapes as a LangGraph agent, so
/analyze and /analyze/stream work unchanged.
"""

import asyncio
import re

from langchain_core.messages import AIMessageChunk

from app import market, valuation


def _money(value) -> str:
    if value is None:
        return "n/a"
    for unit, size in (("trillion", 1e12), ("billion", 1e9), ("million", 1e6)):
        if value >= size:
            return f"${value / size:.2f} {unit}"
    return f"${value:,.2f}"


def _first_sentences(text: str, max_chars: int = 320) -> str:
    sentences = re.split(r"(?<=[a-z0-9)])\.\s+(?=[A-Z])", (text or "").strip())
    out = ""
    for s in sentences:
        s = s.rstrip(".") + "."
        if out and len(out) + len(s) > max_chars:
            break
        out = f"{out} {s}".strip()
    return out


def describe(d: dict, ind: dict) -> str:
    if "error" in d:
        return d["error"]

    t, name = d["ticker"], d["name"]
    parts = []
    where = ", ".join(x for x in (d.get("city"), d.get("country")) if x)
    intro = f"{name} ({t}) is a"
    if d.get("sector"):
        intro += f" {d['sector']} company"
    else:
        intro += " publicly traded company"
    if d.get("industry"):
        intro += f" in the {d['industry'].lower()} industry"
    if where:
        intro += f", based in {where}"
    if d.get("employees"):
        intro += f", with about {d['employees']:,} employees"
    parts.append(intro + ".")

    summary = _first_sentences(d.get("summary"))
    if summary:
        parts.append(summary)

    price = f"The stock trades at ${d['price']:.2f}"
    if d.get("change_pct") is not None:
        price += f" ({d['change_pct']:+.2f}% on the day)"
    if d.get("market_cap"):
        price += f", for a market value of {_money(d['market_cap'])}"
    parts.append(price + ".")

    lo, hi = d.get("week52_low"), d.get("week52_high")
    if lo and hi and hi > lo:
        pos = (d["price"] - lo) / (hi - lo) * 100
        parts.append(
            f"Over the past year it has ranged from ${lo:.2f} to ${hi:.2f}, "
            f"and it now sits {pos:.0f}% of the way up that range."
        )

    val = []
    if d.get("trailing_pe"):
        val.append(f"a trailing P/E of {d['trailing_pe']:.1f}")
    if d.get("forward_pe"):
        val.append(f"a forward P/E of {d['forward_pe']:.1f}")
    if d.get("revenue_growth") is not None:
        g = d["revenue_growth"] * 100
        val.append(f"revenue growth of {g:.0f}% year over year" if abs(g) >= 10
                   else f"revenue growth of {g:.1f}% year over year")
    if val:
        parts.append("It carries " + ", ".join(val[:-1])
                     + (" and " if len(val) > 1 else "") + val[-1] + ".")

    if d.get("target_mean") and d.get("target_upside_pct") is not None:
        rec = (d.get("recommendation") or "").replace("_", " ")
        parts.append(
            f"Analysts' average price target is ${d['target_mean']:.2f} "
            f"({d['target_upside_pct']:+.0f}% from here)"
            + (f", with a consensus rating of \"{rec}\"." if rec else ".")
        )
    return " ".join(parts)


def decide(d: dict, ind: dict, news: dict) -> tuple[str, str]:
    """Return (paragraph, verdict)."""
    t = d.get("ticker", "")
    bull = bear = 0
    parts = []

    if "error" in ind:
        parts.append(f"Technical indicators are unavailable ({ind['error']}).")
    else:
        sigs = ind["signals"]
        bull += sum(s["signal"] == "bullish" for s in sigs)
        bear += sum(s["signal"] == "bearish" for s in sigs)
        mood = ("bullish" if bull > bear + 1 else "bearish" if bear > bull + 1
                else "mixed")
        notes = [s["note"] for s in sigs]
        parts.append(
            f"The technical picture is {mood}: "
            + "; ".join(notes[:-1]) + ("; and " if len(notes) > 1 else "")
            + notes[-1] + "."
        )

    items = news.get("items", [])
    if items:
        pos = sum(i["sentiment"] == "positive" for i in items)
        neg = sum(i["sentiment"] == "negative" for i in items)
        tone = ("positive" if pos > neg else "negative" if neg > pos else "balanced")
        sentence = (f"Of the {len(items)} most recent headlines, {pos} read positive "
                    f"and {neg} negative, so the news flow is {tone}")
        lead = next((i for i in items if i["sentiment"] == tone), None) \
            if tone != "balanced" else None
        if lead:
            sentence += f", led by \"{lead['title']}\""
        parts.append(sentence + ".")
        if pos > neg:
            bull += 1
        elif neg > pos:
            bear += 1
    else:
        parts.append("No recent news could be retrieved, so the call rests on the "
                     "indicators alone.")

    score = bull - bear
    if score >= 2:
        verdict = "Buy"
        why = ("most signals point the same way, which favors adding a position, "
               "ideally sized for the stock's volatility")
    elif score <= -2:
        verdict = "Avoid"
        why = ("the weight of evidence is negative, so it makes sense to wait for the "
               "trend or the news flow to turn before buying")
    else:
        verdict = "Hold"
        why = ("the signals offset each other, so there is no clear edge to buy or "
               "sell right now")

    vol = ind.get("volatility_pct")
    risk = (f" Expect large swings: annualized volatility is {vol:.0f}%."
            if vol and vol > 45 else "")
    parts.append(
        f"With {bull} bullish and {bear} bearish signals, the verdict for {t} is "
        f"**{verdict}**: {why}.{risk}"
    )
    parts.append("This is a rule-based reading of public data, not financial advice.")
    return " ".join(parts), verdict


def _p(value, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%" if value is not None else "n/a"


def valuation_method(d: dict, v: dict) -> str:
    if "error" in v and "inputs" not in v:
        return v["error"]
    name = d.get("name") or v["ticker"]
    inp, a, g, r = v.get("inputs", {}), v.get("assumptions", {}), v.get("growth", {}), v.get("ratios", {})
    parts = []
    if v.get("dcf_available"):
        parts.append(
            f"To value {name}, the math agent started from normalized free cash flow of "
            f"{_money(inp.get('fcf_normalized'))} a year (the average of the last three "
            f"years), {inp['shares'] / 1e9:.2f} billion shares, "
            f"{_money(inp.get('total_debt'))} of debt and {_money(inp.get('total_cash'))} "
            "of cash."
        )
    else:
        parts.append(f"{name} has negative or missing free cash flow, so a cash-flow "
                     "model cannot be used and the valuation rests on earnings.")
    hist = []
    if g.get("revenue_cagr") is not None:
        hist.append(f"revenue has grown {_p(g['revenue_cagr'])} a year")
    if g.get("fcf_cagr") is not None:
        hist.append(f"free cash flow {_p(g['fcf_cagr'])} a year")
    if hist:
        parts.append("Over the past few years " + " and ".join(hist) + ".")
    if a and v.get("dcf_available"):
        parts.append(
            f"The base case assumes {_p(a['base_growth'])} growth for "
            f"{a['projection_years']} years and {_p(a['terminal_growth'])} after that, "
            f"discounted at {_p(a['discount_rate'])}: a rate from the capital asset "
            f"pricing model, {_p(a['risk_free'], 2)} risk-free plus a beta of "
            f"{a['beta'] or 1:.2f} times a {_p(a['equity_premium'])} equity premium"
            + (", kept within a 7% to 14% range. " if a.get("discount_capped") else ". ")
            + "The bear case halves the growth and adds a point to the discount rate; the "
            "bull case raises growth by half and takes a point off."
        )
    if v.get("eps_used"):
        lead = ("As a cross-check, Graham's revised formula is applied"
                if v.get("dcf_available") else "Graham's revised formula is applied instead,")
        growth = (f" with {_p(min(a['base_growth'], 0.15))} expected growth"
                  if a and not v.get("dcf_available") else "")
        parts.append(f"{lead} to trailing earnings of ${v['eps_used']:.2f} a share{growth}.")
    mult = []
    if r.get("pe_ratio"):
        mult.append(f"a P/E of {r['pe_ratio']:.1f}")
    if r.get("ev_ebitda"):
        mult.append(f"EV/EBITDA of {r['ev_ebitda']:.1f}")
    if v.get("fcf_yield_pct") is not None:
        mult.append(f"a free-cash-flow yield of {v['fcf_yield_pct']:.1f}%")
    if mult:
        parts.append("At today's price the stock trades on " + ", ".join(mult[:-1])
                     + (" and " if len(mult) > 1 else "") + mult[-1] + ".")
    return " ".join(parts)


def valuation_result(d: dict, v: dict) -> str:
    if "fair_value" not in v:
        return (f"{v.get('error', 'A fair value could not be estimated.')} "
                "This is a model estimate, not financial advice.")
    sc = v["scenarios"]
    parts = []
    if sc:
        bits = [f"${sc[k]['fair_value']:.2f}{' a share' if i == 0 else ''} in the {k} case"
                for i, k in enumerate(k for k in ("bear", "base", "bull") if k in sc)]
        parts.append("The discounted cash flow model gives " + ", ".join(bits[:-1])
                     + (" and " if len(bits) > 1 else "") + bits[-1] + ".")
    if v.get("graham"):
        parts.append(f"Graham's formula gives ${v['graham']:.2f}.")
    blend = ("Blending the base case with Graham's value gives"
             if sc and v.get("graham") else "That gives")
    up = v["upside_pct"]
    parts.append(
        f"{blend} a fair value of ${v['fair_value']:.2f} against a price of "
        f"${v['price']:.2f}, {abs(up):.0f}% {'above' if up > 0 else 'below'} today's "
        f"price, so {v['ticker']} looks **{v['verdict']}**."
    )
    conf = f"Confidence in this estimate is {v['confidence']}"
    if v["notes"]:
        notes = " ".join(v["notes"])
        parts.append(f"{conf}: {notes[0].lower()}{notes[1:]}")
    else:
        parts.append(conf + ", since the two methods broadly agree.")
    parts.append("This is a model estimate built on simplified assumptions, "
                 "not financial advice.")
    return " ".join(parts)


class OfflineRunner:
    """Same interface as AgentRunner (ainvoke / astream_events), with no LLM."""

    async def astream_events(self, payload, typing: bool = True):
        ticker = payload["ticker"].upper()
        if payload.get("scenario") == "valuation":
            events = self._valuation_events(ticker)
        else:
            events = self._analysis_events(ticker)
        async for event in events:
            if event["event"] == "text":
                for word in re.findall(r"\S+\s*", event["text"]):
                    yield {
                        "event": "on_chat_model_stream",
                        "data": {"chunk": AIMessageChunk(content=word)},
                    }
                    if typing:
                        await asyncio.sleep(0.008)  # a light typing effect in the UI
            else:
                yield event

    async def _valuation_events(self, ticker):
        yield {"event": "on_tool_start", "name": "price_analyst"}
        details = await asyncio.to_thread(market.get_details, ticker)
        await asyncio.to_thread(valuation.get_inputs, ticker)
        yield {"event": "on_tool_end", "name": "price_analyst"}

        yield {"event": "on_tool_start", "name": "math_analyst"}
        val = await asyncio.to_thread(valuation.get_valuation, ticker)
        yield {"event": "on_tool_end", "name": "math_analyst"}

        if "error" in details:
            yield {"event": "text", "text": details["error"]}
            return
        yield {"event": "text",
               "text": valuation_method(details, val) + "\n\n" + valuation_result(details, val)}

    async def _analysis_events(self, ticker):
        yield {"event": "on_tool_start", "name": "price_analyst"}
        details = await asyncio.to_thread(market.get_details, ticker)
        yield {"event": "on_tool_end", "name": "price_analyst"}

        yield {"event": "on_tool_start", "name": "math_analyst"}
        ind = await asyncio.to_thread(market.get_indicators, ticker)
        yield {"event": "on_tool_end", "name": "math_analyst"}

        yield {"event": "on_tool_start", "name": "news_searcher"}
        news = await asyncio.to_thread(market.get_news, ticker, 5)
        yield {"event": "on_tool_end", "name": "news_searcher"}

        paragraph2, _ = decide(details, ind, news)
        yield {"event": "text", "text": describe(details, ind) + "\n\n" + paragraph2}

    async def ainvoke(self, payload):
        parts = []
        async for event in self.astream_events(payload, typing=False):
            if event["event"] == "on_chat_model_stream":
                parts.append(event["data"]["chunk"].content)
        return {"output": "".join(parts)}
