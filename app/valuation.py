"""Fair value check: is the stock cheap or expensive?

All arithmetic goes through the math sub-agent's tools (dcf_valuation, compound_growth,
compute_financial_ratios, calculate_expression), and every call is recorded as a
"step" so the dashboard can show the math agent's worksheet.
"""

import pandas as pd
import yfinance as yf

from app import market
from app.agents.math_agent import (
    calculate_expression,
    compound_growth,
    compute_financial_ratios,
    dcf_valuation,
)

RISK_FREE = 0.0425          # ~10-year US Treasury yield
EQUITY_PREMIUM = 0.055      # long-run equity risk premium
TERMINAL_GROWTH = 0.025
PROJECTION_YEARS = 10
AAA_YIELD = 5.0             # corporate AAA bond yield, % (Graham's revised formula)
FAIR_BAND = 0.15            # within ±15% of fair value counts as "fairly valued"


def _row(frame: pd.DataFrame, *names) -> list[float]:
    """Oldest-to-newest values of the first matching statement row, NaNs dropped."""
    for name in names:
        if frame is not None and name in frame.index:
            series = frame.loc[name].dropna().sort_index()
            return [float(v) for v in series.values]
    return []


def _clamp(value, low, high):
    return max(low, min(high, value))


class Worksheet:
    """Runs math-agent tools and records each call."""

    def __init__(self):
        self.steps = []

    def run(self, tool, label: str, **args):
        result = tool.invoke(args)
        self.steps.append({"tool": tool.name, "label": label, "args": args,
                           "result": result})
        return result

    def expr(self, label: str, expression: str) -> float | None:
        out = self.run(calculate_expression, label, expression=expression)
        try:
            return float(out)
        except (TypeError, ValueError):
            return None


def _load_inputs(ticker: str) -> dict:
    t = yf.Ticker(ticker)
    info = t.info or {}
    try:
        cashflow, income = t.cashflow, t.income_stmt
    except Exception:
        cashflow = income = None

    fcf_hist = _row(cashflow, "Free Cash Flow")
    rev_hist = _row(income, "Total Revenue", "Operating Revenue")
    try:
        close = t.history(period="5y")["Close"].dropna()
    except Exception:
        close = pd.Series(dtype=float)

    num = market._num
    return {
        "ticker": ticker,
        "price": market.get_details(ticker).get("price"),
        "fcf": fcf_hist[-1] if fcf_hist else num(info.get("freeCashflow")),
        "fcf_history": fcf_hist,
        "revenue_history": rev_hist,
        "revenue_growth_ttm": num(info.get("revenueGrowth")),
        "shares": num(info.get("sharesOutstanding")),
        "total_debt": num(info.get("totalDebt")) or 0.0,
        "total_cash": num(info.get("totalCash")) or 0.0,
        "ebitda": num(info.get("ebitda")),
        "enterprise_value": num(info.get("enterpriseValue")),
        "book_value_per_share": num(info.get("bookValue")),
        "eps": num(info.get("trailingEps")),
        "forward_eps": num(info.get("forwardEps")),
        "beta": num(info.get("beta")),
        "price_5y_start": float(close.iloc[0]) if len(close) else None,
        "price_years": (close.index[-1] - close.index[0]).days / 365.25 if len(close) > 1 else None,
    }


def get_inputs(ticker: str) -> dict:
    ticker = ticker.upper()
    return market._cached(f"val-in:{ticker}", 600, lambda: _load_inputs(ticker),
                          keep=lambda d: d.get("price") is not None)


def _cagr(ws: Worksheet, label: str, history: list[float]):
    if len(history) < 2 or history[0] <= 0 or history[-1] <= 0:
        return None
    out = ws.run(compound_growth, label, start_value=history[0],
                 end_value=history[-1], years=len(history) - 1)
    return out.get("cagr_pct") / 100 if "cagr_pct" in out else None


def _compute(ticker: str) -> dict:
    inp = get_inputs(ticker)
    price = inp["price"]
    if price is None:
        return {"ticker": ticker, "error": f"No market data found for {ticker}."}

    ws = Worksheet()

    # 1. Historical growth
    rev_cagr = _cagr(ws, "Revenue growth per year (CAGR)", inp["revenue_history"])
    fcf_cagr = _cagr(ws, "Free cash flow growth per year (CAGR)", inp["fcf_history"])
    price_cagr = None
    if inp["price_5y_start"] and inp["price_years"]:
        out = ws.run(compound_growth, "Share price growth per year (CAGR)",
                     start_value=round(inp["price_5y_start"], 2),
                     end_value=round(price, 2), years=round(inp["price_years"], 2))
        price_cagr = out.get("cagr_pct", 0) / 100 if "cagr_pct" in out else None

    # 2. Ratios
    equity = (inp["book_value_per_share"] or 0) * (inp["shares"] or 0)
    ratios = ws.run(
        compute_financial_ratios, "Valuation ratios",
        price=round(price, 2),
        earnings_per_share=inp["eps"] or 0.0,
        book_value_per_share=inp["book_value_per_share"] or 0.0,
        enterprise_value=inp["enterprise_value"] or 0.0,
        ebitda=inp["ebitda"] or 0.0,
        total_debt=inp["total_debt"],
        total_equity=equity,
    )
    fcf_yield = None
    if inp["fcf"] and inp["shares"]:
        fcf_yield = ws.expr("Free cash flow yield (%)",
                            f"{inp['fcf']} / ({price} * {inp['shares']}) * 100")

    # 3. Assumptions
    growth_candidates = [g for g in (rev_cagr, fcf_cagr, inp["revenue_growth_ttm"])
                         if g is not None]
    base_growth = _clamp(sorted(growth_candidates)[len(growth_candidates) // 2]
                         if growth_candidates else 0.05, -0.05, 0.20)
    beta = _clamp(inp["beta"] or 1.0, 0.5, 2.5)
    discount = ws.expr(
        "Discount rate from CAPM: risk-free + beta × equity premium (%)",
        f"({RISK_FREE} + {beta} * {EQUITY_PREMIUM}) * 100")
    capm = discount if discount is not None else 9.0
    capm_capped = not 7 <= capm <= 14
    if capm_capped:
        capm = ws.expr("Discount rate used, kept between 7% and 14% (%)",
                       f"min(max({round(capm, 4)}, 7), 14)")
    discount = capm / 100

    scenarios_def = {
        "bear": (base_growth * 0.5 if base_growth > 0 else base_growth - 0.03,
                 discount + 0.01),
        "base": (base_growth, discount),
        "bull": (min(base_growth * 1.5, 0.25) if base_growth > 0 else base_growth + 0.03,
                 max(discount - 0.01, TERMINAL_GROWTH + 0.03)),
    }

    # 4. DCF per scenario, on normalized free cash flow (average of the last 3 years)
    #    so one unusual year doesn't swing the result.
    fcf_base = inp["fcf"]
    recent = inp["fcf_history"][-3:]
    if len(recent) >= 2:
        fcf_base = ws.expr(
            f"Normalized free cash flow: average of the last {len(recent)} years",
            f"({' + '.join(str(v) for v in recent)}) / {len(recent)}")
    scenarios = {}
    dcf_ok = bool(fcf_base and fcf_base > 0 and inp["shares"])
    if dcf_ok:
        for name, (g, r) in scenarios_def.items():
            dcf = ws.run(
                dcf_valuation, f"DCF, {name} case",
                free_cash_flow=fcf_base, growth_rate=round(g, 4),
                discount_rate=round(r, 4), projection_years=PROJECTION_YEARS,
                terminal_growth_rate=TERMINAL_GROWTH,
            )
            if "intrinsic_value" not in dcf:
                continue
            per_share = ws.expr(
                f"Fair value per share, {name} case: (DCF value − debt + cash) ÷ shares",
                f"({dcf['intrinsic_value']} - {inp['total_debt']} + {inp['total_cash']})"
                f" / {inp['shares']}")
            scenarios[name] = {"growth": g, "discount": r, "fair_value": per_share,
                               "enterprise_value": dcf["intrinsic_value"]}

    # 5. Graham's revised formula on trailing earnings:
    #    value = EPS × (8.5 + 2g) × 4.4 / AAA yield, with g capped at 15%.
    graham = None
    eps_used = inp["eps"]
    if eps_used and eps_used > 0:
        g_pct = round(_clamp(base_growth * 100, 0, 15), 2)
        graham = ws.expr(
            f"Graham value: EPS × (8.5 + 2 × {g_pct}) × 4.4 ÷ {AAA_YIELD}% AAA yield",
            f"{eps_used} * (8.5 + 2 * {g_pct}) * 4.4 / {AAA_YIELD}")

    # 6. Blend and verdict
    parts = [v for v in (scenarios.get("base", {}).get("fair_value"), graham)
             if v and v > 0]
    if not parts:
        return {"ticker": ticker, "price": price, "inputs": inp, "steps": ws.steps,
                "error": "Not enough positive cash flow or earnings to estimate a fair value."}
    if len(parts) > 1:
        fair = ws.expr("Blended fair value: average of base DCF and Graham",
                       f"({parts[0]} + {parts[1]}) / 2")
    else:
        fair = parts[0]
    upside = ws.expr("Upside to fair value (%)", f"({fair} / {price} - 1) * 100")

    notes = []
    sector = market.get_details(ticker).get("sector")
    if not dcf_ok:
        notes.append("Free cash flow is negative or missing, so the DCF was skipped "
                     "and only the Graham formula was used.")
    if graham is None:
        notes.append("Earnings are negative or missing, so the Graham formula was skipped.")
    spread = max(parts) / min(parts) if len(parts) > 1 else None
    if spread and spread > 1.5:
        notes.append(f"The two methods disagree by {spread:.1f}×, so treat the blend "
                     "as a rough midpoint.")
    if sector == "Financial Services":
        notes.append("Free-cash-flow models fit banks and insurers poorly; "
                     "book value and dividends matter more for them.")
    if sector == "Financial Services" or len(parts) == 1 or (spread and spread > 2.5):
        confidence = "low"
    elif spread and spread > 1.5:
        confidence = "medium"
    else:
        confidence = "high"

    if upside is None:
        verdict = "Unknown"
    elif upside > FAIR_BAND * 100:
        verdict = "Undervalued"
    elif upside < -FAIR_BAND * 100:
        verdict = "Overvalued"
    else:
        verdict = "Fairly valued"

    return {
        "ticker": ticker,
        "price": price,
        "fair_value": fair,
        "upside_pct": upside,
        "verdict": verdict,
        "confidence": confidence,
        "notes": notes,
        "scenarios": scenarios,
        "graham": graham,
        "eps_used": eps_used,
        "ratios": ratios,
        "fcf_yield_pct": fcf_yield,
        "growth": {"revenue_cagr": rev_cagr, "fcf_cagr": fcf_cagr,
                   "price_cagr": price_cagr, "revenue_growth_ttm": inp["revenue_growth_ttm"]},
        "assumptions": {"base_growth": base_growth, "discount_rate": discount,
                        "beta": inp["beta"], "terminal_growth": TERMINAL_GROWTH,
                        "projection_years": PROJECTION_YEARS,
                        "risk_free": RISK_FREE, "equity_premium": EQUITY_PREMIUM,
                        "aaa_yield": AAA_YIELD, "discount_capped": capm_capped},
        "inputs": {**{k: inp[k] for k in ("fcf", "shares", "total_debt", "total_cash",
                                          "eps", "forward_eps", "ebitda")},
                   "fcf_normalized": fcf_base},
        "dcf_available": dcf_ok,
        "steps": ws.steps,
    }


def get_valuation(ticker: str) -> dict:
    ticker = ticker.upper()
    return market._cached(f"val:{ticker}", 300, lambda: _compute(ticker),
                          keep=lambda d: "error" not in d)
