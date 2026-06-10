"""Responder node — LLM, streaming.

The only node whose tokens we stream to the UI. It turns the pipeline result
(list of bugs + patch + validation) into a friendly conversational reply, and
is also where a 'no code in this turn' chat path lands.
"""
from __future__ import annotations

import json

from langchain_core.messages import SystemMessage

from src.llm_factory import get_llm
from src.prompts import RESPONDER_SYSTEM, CHAT_SYSTEM
from src.state import AgentState


def responder(state: AgentState) -> dict:
    llm = get_llm(streaming=True)

    if not state.get("has_code"):
        # Follow-up / general question — answer from conversation memory.
        msgs = [SystemMessage(content=CHAT_SYSTEM)] + state["messages"]
        resp = llm.invoke(msgs)
        return {"messages": [resp]}

    bugs = state.get("analysis") or []
    validation = ("passed" if state.get("test_passed") else "did not pass")
    summary = (
        f"BUGS FOUND ({len(bugs)}):\n{json.dumps(bugs, indent=2)}\n\n"
        f"CORRECTED CODE:\n{state.get('patch')}\n\n"
        f"VALIDATION: {validation} — {state.get('test_output')}"
    )
    msgs = (
        [SystemMessage(content=RESPONDER_SYSTEM)]
        + state["messages"]
        + [SystemMessage(content="Pipeline result to summarise:\n" + summary)]
    )
    resp = llm.invoke(msgs)
    return {"messages": [resp]}
