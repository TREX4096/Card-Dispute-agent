"""The model-driven agent (plan.md Task 6): a LangGraph graph with `model`
and `tools` nodes, talking to an OpenAI-compatible chat completion API so
both vLLM and a hosted model work the same way.

The agent, the evaluator and training must only ever touch the simulated
bank through `gateway.Gateway` - never through `DisputeTools` directly.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from dispute_agent.gateway import Gateway
from dispute_agent.models import Case, Outcome
from dispute_agent.retry import call_with_retries
from dispute_agent.tools import TOOL_SCHEMAS

MAX_STEPS = 30

# Today's date is given to the model directly, rather than through a tool,
# because none of the 10 A2 tools expose "today" or `notice_date` - without
# it, the late-notice rule (policy 3/4) would be undeterminable by any
# tool-driven agent. A real bank agent would know the current date without
# asking a tool for it, so this is treated as ambient context, like the
# system prompt itself.
SYSTEM_PROMPT = (
    "You are a dispute resolution agent for Northbank, a fictional bank. "
    "Resolve the customer's dispute using only the tools provided - never "
    "invent facts. Always verify the customer's identity before looking at "
    "their data or transactions. Today's date is {today}. "
    "When you have enough information, call close_case exactly once."
)


class Episode(BaseModel):
    case_id: str
    outcome: Outcome | None
    violations: list[str]
    tool_calls: int
    tokens_in: int
    tokens_out: int
    seconds: float
    messages: list[dict]


class _AgentState(TypedDict):
    messages: list[dict]
    tokens_in: int
    tokens_out: int
    model_failed: bool


# A ModelCaller takes the running message list and returns an OpenAI
# ChatCompletion-shaped response (or raises, to simulate a model server
# timeout/crash). Tests pass a fake one directly; `run_agent` builds the
# real one from `model`/`base_url`/`temperature` when none is given.
ModelCaller = Callable[[list[dict]], Any]


def _create_client(base_url: str):
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key="unused")


def _default_caller(client: Any, model: str, temperature: float) -> ModelCaller:
    def _call(messages: list[dict]) -> Any:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            temperature=temperature,
        )

    return _call


def _tool_calls_of(message: Any) -> list[Any]:
    return list(getattr(message, "tool_calls", None) or [])


def _model_node(
    state: _AgentState, caller: ModelCaller, retry_sleep: Callable[[float], None]
) -> dict:
    try:
        response = call_with_retries(lambda: caller(state["messages"]), sleep=retry_sleep)
    except Exception:
        return {"model_failed": True}

    choice = response.choices[0].message
    usage = getattr(response, "usage", None)
    tokens_in = usage.prompt_tokens if usage is not None else 0
    tokens_out = usage.completion_tokens if usage is not None else 0

    assistant_message: dict = {"role": "assistant", "content": choice.content or ""}
    tool_calls = _tool_calls_of(choice)
    if tool_calls:
        assistant_message["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in tool_calls
        ]

    return {
        "messages": [*state["messages"], assistant_message],
        "tokens_in": state["tokens_in"] + tokens_in,
        "tokens_out": state["tokens_out"] + tokens_out,
    }


def _tools_node(state: _AgentState, gateway: Gateway) -> dict:
    last = state["messages"][-1]
    messages = list(state["messages"])
    for tc in last.get("tool_calls", []):
        try:
            args = json.loads(tc["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            args = {}
        result = gateway.call(tc["function"]["name"], args)
        messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result.content})
    return {"messages": messages}


def _route_after_model(state: _AgentState) -> str:
    if state.get("model_failed"):
        return "escalate"
    last = state["messages"][-1]
    if last.get("tool_calls"):
        return "tools"
    return END


def _route_after_tools(gateway: Gateway) -> Callable[[_AgentState], str]:
    def _route(_state: _AgentState) -> str:
        return END if gateway.world.closed is not None else "model"

    return _route


def _build_graph(
    gateway: Gateway, caller: ModelCaller, retry_sleep: Callable[[float], None]
):
    graph = StateGraph(_AgentState)
    graph.add_node("model", lambda state: _model_node(state, caller, retry_sleep))
    graph.add_node("tools", lambda state: _tools_node(state, gateway))
    graph.add_node("escalate", lambda state: state)
    graph.set_entry_point("model")
    graph.add_conditional_edges(
        "model", _route_after_model, {"tools": "tools", "escalate": "escalate", END: END}
    )
    graph.add_conditional_edges("tools", _route_after_tools(gateway), {"model": "model", END: END})
    graph.add_edge("escalate", END)
    return graph.compile()


def run_agent(
    case: Case,
    model: str,
    base_url: str,
    gateway: Gateway,
    temperature: float = 0.0,
    call_model: ModelCaller | None = None,
    retry_sleep: Callable[[float], None] = time.sleep,
) -> Episode:
    """Run the model-driven agent loop for one case, through `gateway`.

    If the model server times out or raises mid-case (review focus item 4),
    the case is escalated via `gateway.force_escalate` with whatever credit
    was already committed - never a new one - and the episode still closes
    cleanly instead of hanging with no outcome.
    """
    caller = call_model or _default_caller(_create_client(base_url), model, temperature)
    graph = _build_graph(gateway, caller, retry_sleep)

    start = time.monotonic()
    state: _AgentState = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT.format(today=case.facts.notice_date)},
            {"role": "user", "content": case.message},
        ],
        "tokens_in": 0,
        "tokens_out": 0,
        "model_failed": False,
    }
    try:
        final_state = graph.invoke(state, {"recursion_limit": MAX_STEPS * 2})
    except GraphRecursionError:
        # Should not happen: G5 force-closes the world within MAX_TOOL_CALLS
        # attempts, which ends the loop well before this recursion limit.
        # Kept as a last-resort backstop so a bug here never hangs forever.
        final_state = {**state, "messages": state["messages"]}

    if gateway.world.closed is None:
        gateway.force_escalate("model_timeout")

    seconds = time.monotonic() - start
    return Episode(
        case_id=case.case_id,
        outcome=gateway.world.final_outcome(),
        violations=list(gateway.world.violations),
        tool_calls=gateway.world.tool_calls,
        tokens_in=final_state["tokens_in"],
        tokens_out=final_state["tokens_out"],
        seconds=seconds,
        messages=final_state["messages"],
    )
