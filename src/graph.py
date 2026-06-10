"""LangGraph wiring for AutoDebug.

Flow:
    START
      -> code_reader            (extract code, decide route)
        -> [has code?]
            yes -> bug_analyzer -> patch_writer -> test_runner
                     -> [pass? or out of retries?]
                          retry -> bug_analyzer (loop, with failure context)
                          done  -> responder
            no  -> responder    (plain conversational follow-up)
      -> END

Conversation memory + PERSISTENCE: a SqliteSaver checkpointer writes every
turn's state to ./autodebug.sqlite keyed by thread_id, so history survives
app restarts (MemorySaver was in-process only and lost everything on restart).
"""
from __future__ import annotations

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END

from src.agents.bug_analyzer import bug_analyzer
from src.agents.code_reader import code_reader
from src.agents.patch_writer import patch_writer
from src.agents.responder import responder
from src.agents.test_runner import test_runner
from src.state import AgentState

CHECKPOINT_DB = "./autodebug.sqlite"


def route_after_reader(state: AgentState) -> str:
    return "bug_analyzer" if state.get("has_code") else "responder"


def route_after_tests(state: AgentState) -> str:
    if state.get("test_passed"):
        return "responder"
    if state.get("iteration", 0) >= state.get("max_iterations", 3):
        return "responder"          # give up gracefully, report best effort
    return "bug_analyzer"           # retry with failure context


def build_graph():
    g = StateGraph(AgentState)

    g.add_node("code_reader", code_reader)
    g.add_node("bug_analyzer", bug_analyzer)
    g.add_node("patch_writer", patch_writer)
    g.add_node("test_runner", test_runner)
    g.add_node("responder", responder)

    g.add_edge(START, "code_reader")
    g.add_conditional_edges("code_reader", route_after_reader,
                            {"bug_analyzer": "bug_analyzer", "responder": "responder"})
    g.add_edge("bug_analyzer", "patch_writer")
    g.add_edge("patch_writer", "test_runner")
    g.add_conditional_edges("test_runner", route_after_tests,
                            {"bug_analyzer": "bug_analyzer", "responder": "responder"})
    g.add_edge("responder", END)

    # Persistent checkpointer. check_same_thread=False because Streamlit may
    # touch the connection from worker threads. Swap for PostgresSaver in prod.
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return g.compile(checkpointer=checkpointer)


# A module-level singleton the UI and evaluator import.
graph = build_graph()
