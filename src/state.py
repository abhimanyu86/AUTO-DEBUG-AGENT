"""Shared state passed between every node in the LangGraph graph.

`messages` gives us conversation memory (the add_messages reducer appends
new turns instead of overwriting). Everything else is per-debug-run scratch
space that the four agents fill in as they execute.
"""
from __future__ import annotations

from typing import Annotated, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # --- conversation memory ---
    messages: Annotated[list[BaseMessage], add_messages]

    # --- routing ---
    has_code: bool                       # did the latest user turn contain code?

    # --- CodeReader output ---
    code: Optional[str]                  # the code under repair
    language: Optional[str]
    code_context: Optional[str]          # chunked / structural summary

    # --- BugAnalyzer output ---
    retrieved_patterns: Optional[str]    # RAG-grounded bug patterns
    analysis: Optional[list[dict]]       # list of {bug_type, location, root_cause, confidence}

    # --- PatchWriter output ---
    patch: Optional[str]                 # the proposed fixed code

    # --- TestRunner output ---
    test_passed: Optional[bool]
    test_output: Optional[str]

    # --- loop control ---
    iteration: int
    max_iterations: int
