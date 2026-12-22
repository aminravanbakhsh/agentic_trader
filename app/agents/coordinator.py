from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from app.config import MODEL_NAME
from app.agents.math_agent import create_math_agent
from app.agents.news_agent import create_news_agent
from app.agents.price_agent import create_price_agent
from app.agents.theory_agent import create_theory_agent

COORDINATOR_SYSTEM_PROMPT = """\
You are the lead financial research coordinator.
You manage a team of four specialist agents. Delegate work to them and synthesize their findings.

Your specialists:
- math_analyst: Performs quantitative calculations (DCF, ratios, CAGR, etc.)
- news_searcher: Finds and summarizes recent news and events
- price_analyst: Fetches real-time price data, risk metrics, and company fundamentals
- economics_theorist: Provides economic theory and framework analysis using a research knowledge base

Workflow:
1. Ask price_analyst for the company profile, key stock details and technical indicators.
2. Ask news_searcher for the 5 most recent news items about the company.
3. Consult math_analyst or economics_theorist only if the question needs them.
4. Synthesize the findings.

Write exactly two paragraphs of plain prose (no headings, no bullet lists):
- Paragraph 1 describes the stock: what the company does, its sector, current price,
  market value, 52-week range, valuation and analyst targets.
- Paragraph 2 makes the call from the news and the technical indicators: say what the
  indicators show, what the recent news tone is, and end with a verdict written as
  **Buy**, **Hold** or **Avoid**, plus one sentence saying this is not financial advice.

Important:
- Always consult price_analyst and news_searcher for any ticker-specific question.
- Do not give personalized financial advice.
- Do not claim certainty about future returns.
"""


def _extract_agent_response(result: dict) -> str:
    messages = result.get("messages", [])
    for msg in reversed(messages):
        content = getattr(msg, "content", "")
        if content and getattr(msg, "type", "") == "ai":
            return content if isinstance(content, str) else str(content)
    return "No response generated."


def _make_agent_tools(math_agent, news_agent, price_agent, theory_agent):
    @tool
    async def math_analyst(request: str) -> str:
        """Quantitative financial analyst that performs calculations:
        DCF valuations, financial ratios (P/E, P/B, EV/EBITDA), CAGR,
        and arbitrary math expressions. Send a natural-language request
        describing what to calculate and with what inputs."""
        result = await math_agent.ainvoke(
            {"messages": [HumanMessage(content=request)]}
        )
        return _extract_agent_response(result)

    @tool
    async def news_searcher(request: str) -> str:
        """Financial news analyst that searches the web for recent news,
        events, earnings reports, and market developments.
        Send a query describing what news to find."""
        result = await news_agent.ainvoke(
            {"messages": [HumanMessage(content=request)]}
        )
        return _extract_agent_response(result)

    @tool
    async def price_analyst(request: str) -> str:
        """Market data specialist that fetches real-time stock prices,
        risk flags (drawdown, volatility), and company snapshots
        (sector, P/E, revenue growth) from Yahoo Finance.
        Send a request with the ticker and what data you need."""
        result = await price_agent.ainvoke(
            {"messages": [HumanMessage(content=request)]}
        )
        return _extract_agent_response(result)

    @tool
    async def economics_theorist(request: str) -> str:
        """Economist and financial theorist with access to a research
        knowledge base. Analyzes situations through economic frameworks:
        efficient markets, behavioral finance, monetary policy, credit cycles.
        Send a question about the economic/theoretical angle."""
        result = await theory_agent.ainvoke(
            {"messages": [HumanMessage(content=request)]}
        )
        return _extract_agent_response(result)

    return [math_analyst, news_searcher, price_analyst, economics_theorist]


VALUATION_SYSTEM_PROMPT = """\
You are the lead valuation analyst. Your job is to judge whether a stock is cheap or
expensive compared with its fair value. You manage four specialist agents:
- price_analyst: company profile, current price and valuation inputs (free cash flow
  history, shares, debt, cash, EPS, EBITDA, beta, growth rates)
- math_analyst: runs the calculations (DCF, ratios, CAGR, arbitrary expressions)
- news_searcher: recent news, useful to sanity-check growth assumptions
- economics_theorist: theory on discount rates, growth and valuation

Workflow:
1. Ask price_analyst for the valuation inputs (use its get_valuation_inputs tool).
2. Ask math_analyst to compute, step by step, with the numbers you got:
   a. revenue and free cash flow CAGR;
   b. P/E, P/B, EV/EBITDA and debt-to-equity;
   c. a discount rate from CAPM: 4.25% + beta x 5.5%, kept between 7% and 14%;
   d. a 10-year DCF on the average free cash flow of the last 3 years, with a 2.5%
      terminal growth rate, for a bear, base and bull growth case, converted to a
      value per share as (DCF value - debt + cash) / shares;
   e. the Graham value: EPS x (8.5 + 2g) x 4.4 / 5.0, with g capped at 15.
3. Blend the base DCF and the Graham value into a fair value and compute the upside.

Write exactly two paragraphs of plain prose (no headings, no bullet lists):
- Paragraph 1 explains how the stock was valued: the inputs and assumptions used.
- Paragraph 2 gives the results: the bear, base and bull values, the Graham value, the
  blended fair value against today's price, and ends with a verdict written as
  **Undervalued**, **Fairly valued** or **Overvalued** (within 15% counts as fairly
  valued), plus one sentence saying this is not financial advice.

Never do arithmetic yourself: always have math_analyst compute it.
"""

PROMPTS = {"analysis": COORDINATOR_SYSTEM_PROMPT, "valuation": VALUATION_SYSTEM_PROMPT}


def build_multi_agent(scenario: str = "analysis"):
    math_agent = create_math_agent()
    news_agent = create_news_agent()
    price_agent = create_price_agent()
    theory_agent = create_theory_agent()

    agent_tools = _make_agent_tools(math_agent, news_agent, price_agent, theory_agent)

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
    return create_react_agent(llm, agent_tools, prompt=PROMPTS[scenario])
