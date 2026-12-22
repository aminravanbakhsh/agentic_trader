import logging

import openai

from app.agents.offline import OfflineRunner
from app.config import LLM_MODE, OPENAI_API_KEY

logger = logging.getLogger(__name__)

# Set once OpenAI rejects the key, so later requests skip straight to offline mode.
_openai_key_rejected = False


def _extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


class AgentRunner:
    def __init__(self, agent_graph):
        self.agent_graph = agent_graph

    async def astream_events(self, payload):
        user_prompt = f"Ticker: {payload['ticker']}\nQuestion: {payload['question']}"
        async for event in self.agent_graph.astream_events(
            {"messages": [{"role": "user", "content": user_prompt}]},
            version="v2",
        ):
            yield event

    async def ainvoke(self, payload):
        user_prompt = f"Ticker: {payload['ticker']}\nQuestion: {payload['question']}"
        result = await self.agent_graph.ainvoke(
            {"messages": [{"role": "user", "content": user_prompt}]}
        )

        messages = result.get("messages", [])
        if not messages:
            return {"output": "No answer generated"}

        last = messages[-1]
        content = getattr(last, "content", "")
        return {"output": _extract_text(content) or "No answer generated"}


class FallbackRunner:
    """Try the LLM agent; if OpenAI rejects the key, answer in offline mode instead."""

    def __init__(self, runner: AgentRunner):
        self.runner = runner
        self.offline = OfflineRunner()

    def _mark_rejected(self, exc):
        global _openai_key_rejected
        _openai_key_rejected = True
        logger.warning("OpenAI rejected the API key (%s); using offline mode.", exc)

    async def astream_events(self, payload):
        try:
            async for event in self.runner.astream_events(payload):
                yield event
            return
        except openai.AuthenticationError as exc:
            # The coordinator calls the model before emitting anything the
            # client sees, so switching here never mixes the two answers.
            self._mark_rejected(exc)
        async for event in self.offline.astream_events(payload):
            yield event

    async def ainvoke(self, payload):
        try:
            return await self.runner.ainvoke(payload)
        except openai.AuthenticationError as exc:
            self._mark_rejected(exc)
        return await self.offline.ainvoke(payload)


async def build_agent(scenario: str = "analysis"):
    if LLM_MODE == "offline":
        return OfflineRunner()
    if LLM_MODE == "auto" and (not OPENAI_API_KEY or _openai_key_rejected):
        return OfflineRunner()

    from app.agents.coordinator import build_multi_agent

    runner = AgentRunner(build_multi_agent(scenario))
    return runner if LLM_MODE == "openai" else FallbackRunner(runner)
