"""Market data for the dashboard: stock details, technical indicators and company news.

Everything here is keyless (Yahoo Finance, DuckDuckGo). Results are cached for a few
minutes so the dashboard and the analysis can share them without hitting rate limits.
"""

import re
import threading
import time
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

_cache: dict = {}
_cache_lock = threading.Lock()


def _cached(key: str, ttl: float, fn, keep=lambda value: True):
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    value = fn()
    if keep(value):
        with _cache_lock:
            _cache[key] = (now, value)
    return value


def _num(value):
    return float(value) if isinstance(value, (int, float)) and value == value else None


# ---------------------------------------------------------------- details


def _load_details(ticker: str) -> dict:
    info = {}
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        pass

    price = _num(info.get("currentPrice")) or _num(info.get("regularMarketPrice"))
    prev = _num(info.get("previousClose")) or _num(info.get("regularMarketPreviousClose"))
    if price is None:
        try:
            close = yf.Ticker(ticker).history(period="5d")["Close"].dropna()
            if len(close):
                price = float(close.iloc[-1])
                prev = float(close.iloc[-2]) if len(close) > 1 else None
        except Exception:
            pass
    if price is None:
        return {"ticker": ticker, "error": f"No market data found for {ticker}."}

    change = price - prev if prev else None
    target = _num(info.get("targetMeanPrice"))
    return {
        "ticker": ticker,
        "name": info.get("longName") or info.get("shortName") or ticker,
        "exchange": info.get("fullExchangeName") or info.get("exchange"),
        "currency": info.get("currency") or "USD",
        "market_state": info.get("marketState"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "website": info.get("website"),
        "employees": info.get("fullTimeEmployees"),
        "city": info.get("city"),
        "country": info.get("country"),
        "summary": info.get("longBusinessSummary"),
        "price": price,
        "previous_close": prev,
        "change": change,
        "change_pct": change / prev * 100 if change is not None else None,
        "open": _num(info.get("open")),
        "day_low": _num(info.get("dayLow")),
        "day_high": _num(info.get("dayHigh")),
        "week52_low": _num(info.get("fiftyTwoWeekLow")),
        "week52_high": _num(info.get("fiftyTwoWeekHigh")),
        "volume": _num(info.get("volume")),
        "avg_volume": _num(info.get("averageVolume")),
        "market_cap": _num(info.get("marketCap")),
        "trailing_pe": _num(info.get("trailingPE")),
        "forward_pe": _num(info.get("forwardPE")),
        "eps": _num(info.get("trailingEps")),
        "beta": _num(info.get("beta")),
        # yfinance 1.x already reports dividendYield in percent.
        "dividend_yield_pct": _num(info.get("dividendYield")),
        "profit_margin": _num(info.get("profitMargins")),
        "revenue_growth": _num(info.get("revenueGrowth")),
        "target_mean": target,
        "target_upside_pct": (target / price - 1) * 100 if target else None,
        "recommendation": info.get("recommendationKey"),
    }


def get_details(ticker: str) -> dict:
    ticker = ticker.upper()
    return _cached(f"details:{ticker}", 300, lambda: _load_details(ticker),
                   keep=lambda d: "error" not in d)


# ---------------------------------------------------------------- indicators


def _rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain.iloc[-1] / loss.iloc[-1] if loss.iloc[-1] else float("inf")
    return 100 - 100 / (1 + rs)


def _ret(close: pd.Series, days: int):
    if len(close) <= days:
        return None
    return float((close.iloc[-1] / close.iloc[-1 - days] - 1) * 100)


def _load_indicators(ticker: str) -> dict:
    try:
        close = yf.Ticker(ticker).history(period="1y")["Close"].dropna()
    except Exception as exc:
        return {"error": f"Price history unavailable: {exc}"}
    if len(close) < 30:
        return {"error": "Not enough price history to compute indicators."}

    last = float(close.iloc[-1])
    sma = {n: float(close.rolling(n).mean().iloc[-1]) if len(close) >= n else None
           for n in (20, 50, 200)}
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd, signal = float(macd_line.iloc[-1]), float(macd_signal.iloc[-1])
    rsi = float(_rsi(close))
    daily = close.pct_change().dropna()
    vol = float(daily.tail(63).std() * 252 ** 0.5 * 100)
    drawdown = float((close / close.cummax() - 1).min() * 100)
    r1m, r3m, r1y = _ret(close, 21), _ret(close, 63), _ret(close, len(close) - 1)

    signals = []

    def add(name, value, signal, note):
        signals.append({"name": name, "value": value, "signal": signal, "note": note})

    if sma[50]:
        above = last > sma[50]
        add("Price vs SMA 50", f"${sma[50]:.2f}", "bullish" if above else "bearish",
            f"price is {'above' if above else 'below'} its 50-day average")
    if sma[50] and sma[200]:
        golden = sma[50] > sma[200]
        add("SMA 50 vs SMA 200", f"${sma[200]:.2f}", "bullish" if golden else "bearish",
            "the 50-day average is "
            + ("above the 200-day (long-term uptrend)" if golden
               else "below the 200-day (long-term downtrend)"))
    if rsi >= 70:
        add("RSI (14)", f"{rsi:.0f}", "bearish", f"RSI is {rsi:.0f}, overbought")
    elif rsi <= 30:
        add("RSI (14)", f"{rsi:.0f}", "bullish", f"RSI is {rsi:.0f}, oversold")
    else:
        add("RSI (14)", f"{rsi:.0f}", "neutral", f"RSI is {rsi:.0f}, neutral")
    add("MACD", f"{macd:.2f} / {signal:.2f}", "bullish" if macd > signal else "bearish",
        f"MACD is {'above' if macd > signal else 'below'} its signal line")
    if r1m is not None:
        sig = "bullish" if r1m > 3 else "bearish" if r1m < -3 else "neutral"
        add("1-month momentum", f"{r1m:+.1f}%", sig,
            f"the stock is {r1m:+.1f}% over the past month")

    return {
        "last_close": last,
        "sma20": sma[20], "sma50": sma[50], "sma200": sma[200],
        "rsi14": rsi, "macd": macd, "macd_signal": signal,
        "return_1m_pct": r1m, "return_3m_pct": r3m, "return_1y_pct": r1y,
        "volatility_pct": vol, "max_drawdown_1y_pct": drawdown,
        "signals": signals,
    }


def get_indicators(ticker: str) -> dict:
    ticker = ticker.upper()
    return _cached(f"ind:{ticker}", 300, lambda: _load_indicators(ticker),
                   keep=lambda d: "error" not in d)


# ---------------------------------------------------------------- news

_POSITIVE = {
    "beat", "beats", "surge", "surges", "surged", "soar", "soars", "record", "upgrade",
    "upgraded", "growth", "rally", "rallies", "gain", "gains", "strong", "raise",
    "raises", "bullish", "outperform", "jump", "jumps", "rise", "rises", "rebound",
    "tops", "boost", "boosts", "wins", "approval", "bargain", "bulls", "upside",
    "climb", "climbs", "higher", "optimism", "breakout", "added", "beating", "buy",
}
_NEGATIVE = {
    "miss", "misses", "plunge", "plunges", "fall", "falls", "drop", "drops",
    "downgrade", "downgraded", "lawsuit", "probe", "investigation", "weak", "cut",
    "cuts", "bearish", "underperform", "slump", "slumps", "decline", "declines",
    "ban", "tariff", "tariffs", "selloff", "sell-off", "crash", "fears", "warning",
    "layoffs", "recall", "curbs", "curb", "restrictions", "bears", "sinks", "sink",
    "concerns", "pressure", "lower", "tumble", "tumbles", "slides", "slide", "risks",
    "sell", "losses", "loss", "struggles",
}


def sentiment(text: str) -> str:
    words = set(re.findall(r"[a-z\-]+", text.lower()))
    score = len(words & _POSITIVE) - len(words & _NEGATIVE)
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


def _brand(name: str) -> str:
    return re.sub(r"[,.]?\s+(Corporation|Corp|Inc|Incorporated|Ltd|Limited|plc|"
                  r"Holdings|Company|Co|Group|N\.V|S\.A|AG|SE)\.?$", "", name or "",
                  flags=re.I).strip()


def _yahoo_news(ticker: str, limit: int) -> list[dict]:
    items = []
    for raw in yf.Ticker(ticker).get_news(count=limit * 2) or []:
        c = raw.get("content", raw)
        url = ((c.get("canonicalUrl") or {}).get("url")
               or (c.get("clickThroughUrl") or {}).get("url") or c.get("link"))
        title = c.get("title")
        if not title or not url:
            continue
        items.append({
            "title": title,
            "summary": c.get("summary") or c.get("description") or "",
            "url": url,
            "source": (c.get("provider") or {}).get("displayName") or c.get("publisher"),
            "date": c.get("pubDate") or c.get("displayTime"),
        })
    return items


def _google_news(query: str, limit: int) -> list[dict]:
    # Google News RSS: keyless, but its terms allow personal, non-commercial use only.
    from email.utils import parsedate_to_datetime
    from xml.etree import ElementTree

    import httpx

    resp = httpx.get(
        "https://news.google.com/rss/search",
        params={"q": f"{query} when:7d", "hl": "en-US", "gl": "US", "ceid": "US:en"},
        timeout=10,
        follow_redirects=True,
    )
    resp.raise_for_status()
    items = []
    for node in ElementTree.fromstring(resp.content).iter("item"):
        title = (node.findtext("title") or "").strip()
        source = (node.findtext("source") or "").strip()
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        date = node.findtext("pubDate")
        try:
            date = parsedate_to_datetime(date).isoformat()
        except (TypeError, ValueError):
            pass
        if title and node.findtext("link"):
            items.append({"title": title, "summary": "", "url": node.findtext("link"),
                          "source": source, "date": date})
        if len(items) >= limit * 2:
            break
    return items


def _ddg_news(query: str, limit: int) -> list[dict]:
    from duckduckgo_search import DDGS

    with DDGS() as ddgs:
        results = list(ddgs.news(query, max_results=limit * 2))
    return [{
        "title": r.get("title"),
        "summary": r.get("body") or "",
        "url": r.get("url"),
        "source": r.get("source"),
        "date": r.get("date"),
    } for r in results if r.get("title") and r.get("url")]


def _load_news(ticker: str, limit: int) -> dict:
    name = _brand(get_details(ticker).get("name") or ticker)
    items, errors = [], []
    attempts = [
        ("Yahoo Finance", lambda: _yahoo_news(ticker, limit)),
        ("Google News", lambda: _google_news(f"{name} {ticker} stock", limit)),
        ("DuckDuckGo", lambda: _ddg_news(f"{name} {ticker}", limit)),
    ]
    for source, fetch in attempts:
        try:
            items = fetch()
            if items:
                break
        except Exception as exc:
            errors.append(f"{source}: {exc}")

    seen, unique = set(), []
    for item in items:
        key = item["title"].strip().lower()
        if key not in seen:
            seen.add(key)
            item["sentiment"] = sentiment(f"{item['title']} {item['summary']}")
            unique.append(item)

    def sort_key(item):
        try:
            return datetime.fromisoformat(str(item["date"]).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return datetime.min.replace(tzinfo=timezone.utc)

    unique.sort(key=sort_key, reverse=True)
    result = {"items": unique[:limit]}
    if not unique:
        result["error"] = "News is unavailable right now. " + "; ".join(errors[-1:])
    return result


def get_news(ticker: str, limit: int = 5) -> dict:
    ticker = ticker.upper()
    return _cached(f"news:{ticker}:{limit}", 900, lambda: _load_news(ticker, limit),
                   keep=lambda d: bool(d["items"]))


# ---------------------------------------------------------------- price history

# range -> (period to fetch, bar interval, how much to keep). Daily and weekly ranges
# fetch extra history so SMA 200 is defined from the first visible bar.
HISTORY_RANGES = {
    "1D": ("1d", "5m", None),
    "5D": ("5d", "15m", None),
    "1M": ("1mo", "60m", None),
    "6M": ("2y", "1d", pd.DateOffset(months=6)),
    "YTD": ("2y", "1d", "ytd"),
    "1Y": ("2y", "1d", pd.DateOffset(years=1)),
    "5Y": ("10y", "1wk", pd.DateOffset(years=5)),
    "MAX": ("max", "1mo", None),
}


def _load_history(ticker: str, rng: str) -> dict:
    period, interval, keep = HISTORY_RANGES[rng]
    try:
        hist = yf.Ticker(ticker).history(period=period, interval=interval)
    except Exception as exc:
        return {"error": f"Price history unavailable: {exc}"}
    hist = hist.dropna(subset=["Open", "High", "Low", "Close"])
    if hist.empty:
        return {"error": f"No price history for {ticker}."}

    close = hist["Close"]
    for n in (20, 50, 200):
        hist[f"sma{n}"] = close.rolling(n).mean()

    if keep == "ytd":
        start = pd.Timestamp(year=hist.index[-1].year, month=1, day=1, tz=hist.index.tz)
        hist = hist[hist.index >= start]
    elif keep is not None:
        hist = hist[hist.index >= hist.index[-1] - keep]

    intraday = interval.endswith("m")

    def stamp(ts):
        # Lightweight Charts shows UTC; shift intraday bars so the axis reads in
        # the exchange's local time. Daily bars use plain dates.
        if intraday:
            return int(ts.timestamp() + ts.utcoffset().total_seconds())
        return ts.strftime("%Y-%m-%d")

    def r(v):
        return None if pd.isna(v) else round(float(v), 4)

    bars = [{
        "time": stamp(ts),
        "open": r(row.Open), "high": r(row.High), "low": r(row.Low), "close": r(row.Close),
        "volume": int(row.Volume) if not pd.isna(row.Volume) else 0,
        "sma20": r(row.sma20), "sma50": r(row.sma50), "sma200": r(row.sma200),
    } for ts, row in hist.iterrows()]

    first, last = bars[0]["open"], bars[-1]["close"]
    base = get_details(ticker).get("previous_close") if rng == "1D" else first
    return {
        "ticker": ticker, "range": rng, "interval": interval, "intraday": intraday,
        "bars": bars,
        "start": bars[0]["time"], "end": bars[-1]["time"],
        "change": last - base if base else None,
        "change_pct": (last / base - 1) * 100 if base else None,
        "high": max(b["high"] for b in bars), "low": min(b["low"] for b in bars),
        "previous_close": get_details(ticker).get("previous_close"),
    }


def get_history(ticker: str, rng: str = "6M") -> dict:
    ticker, rng = ticker.upper(), rng.upper()
    if rng not in HISTORY_RANGES:
        return {"error": f"Unknown range {rng}. Use one of {', '.join(HISTORY_RANGES)}."}
    ttl = 60 if HISTORY_RANGES[rng][1].endswith("m") else 600
    return _cached(f"hist:{ticker}:{rng}", ttl, lambda: _load_history(ticker, rng),
                   keep=lambda d: "error" not in d)
