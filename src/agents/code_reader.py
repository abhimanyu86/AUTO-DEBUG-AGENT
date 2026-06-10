"""CodeReader node — deterministic, no LLM.

Pulls code out of the latest user message, detects the language, and builds a
light structural summary (functions/classes) via the AST. Also decides whether
this turn even contains code, which the graph uses for routing.
"""
from __future__ import annotations

import ast
import re

from langchain_core.messages import HumanMessage
from langsmith import traceable

from src.state import AgentState

_FENCE = re.compile(r"```(\w+)?\n(.*?)```", re.DOTALL)


def _extract_code(text: str) -> tuple[str | None, str]:
    """Return (code, language). Prefer fenced blocks; fall back to heuristics."""
    m = _FENCE.search(text)
    if m:
        lang = (m.group(1) or "python").lower()
        return m.group(2).strip(), lang
    if re.search(r"\b(def|class|import|return|for|while|if)\b", text) and "\n" in text:
        return text.strip(), "python"
    return None, "python"


@traceable(run_type="tool", name="ast_structural_summary")
def _structural_summary(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"(could not parse AST: {e})"
    parts = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            args = ", ".join(a.arg for a in node.args.args)
            parts.append(f"function {node.name}({args}) at line {node.lineno}")
        elif isinstance(node, ast.ClassDef):
            parts.append(f"class {node.name} at line {node.lineno}")
    return "; ".join(parts) if parts else "(no top-level functions or classes)"


def code_reader(state: AgentState) -> dict:
    last_user = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
    )
    text = last_user.content if last_user else ""
    code, language = _extract_code(text if isinstance(text, str) else str(text))

    if code is None:
        return {"has_code": False, "code": None}

    return {
        "has_code": True,
        "code": code,
        "language": language,
        "code_context": _structural_summary(code) if language == "python" else "",
        "iteration": 0,
    }
