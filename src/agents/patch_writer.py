"""PatchWriter node — LLM, built as an LCEL chain.

Fixes EVERY bug from BugAnalyzer in one corrected version. The chain shows up
as a RunnableSequence span in LangSmith:

    patch_writer
      └─ RunnableSequence
           ├─ ChatPromptTemplate
           ├─ ChatGroq            (llm)
           ├─ StrOutputParser
           └─ RunnableLambda      (_strip_fences)
"""
from __future__ import annotations

import json

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from src.llm_factory import get_llm
from src.prompts import PATCH_WRITER_SYSTEM, PATCH_WRITER_USER
from src.state import AgentState


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        body = text.split("```")
        if len(body) >= 2:
            inner = body[1]
            if "\n" in inner:           # drop a leading language tag like "python\n"
                inner = inner.split("\n", 1)[1]
            return inner.strip()
    return text


def patch_writer(state: AgentState) -> dict:
    prev_failure = ""
    if state.get("test_output") and state.get("iteration", 0) > 0:
        prev_failure = f"PREVIOUS PATCH FAILED VALIDATION:\n{state['test_output']}"

    analysis_str = json.dumps(state.get("analysis") or [], indent=2)

    prompt = ChatPromptTemplate.from_messages([
        ("system", PATCH_WRITER_SYSTEM),
        ("human", PATCH_WRITER_USER),
    ])
    chain = prompt | get_llm() | StrOutputParser() | RunnableLambda(_strip_fences)

    patch = chain.invoke({
        "analysis": analysis_str,
        "language": state.get("language", "python"),
        "code": state.get("code", ""),
        "prev_failure": prev_failure,
    })
    return {"patch": patch}
