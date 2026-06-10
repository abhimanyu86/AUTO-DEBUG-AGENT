"""BugAnalyzer node — LLM + RAG, built as an LCEL chain.

The chain (prompt | llm | StrOutputParser | parse) shows up in LangSmith as a
RunnableSequence span, with the ChatGroq call and the RunnableLambda parser
nested inside it — the clean, composable trace shape.

Trace tree under this node:
    bug_analyzer
      ├─ RAG: retrieve bug patterns   (retriever)
      └─ RunnableSequence
           ├─ ChatPromptTemplate
           ├─ ChatGroq                (llm)
           ├─ StrOutputParser
           └─ RunnableLambda          (_parse_bug_list)
"""
from __future__ import annotations

import json

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from src.llm_factory import get_llm
from src.prompts import BUG_ANALYZER_SYSTEM, BUG_ANALYZER_USER
from src.rag.vector_store import retrieve_patterns
from src.state import AgentState


def _parse_bug_list(text: str) -> list[dict]:
    """Parse LLM output into a list of bug dicts, tolerant of stray markdown."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [{"bug_type": "unparseable_analysis", "location": "unknown",
                 "root_cause": text[:300], "confidence": 0.3}]
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return data
    return [{"bug_type": "unknown", "location": "unknown",
             "root_cause": str(data)[:300], "confidence": 0.3}]


def bug_analyzer(state: AgentState) -> dict:
    code = state["code"] or ""
    patterns = retrieve_patterns(code)          # RAG grounding (retriever span)

    error_block = ""
    if state.get("test_output") and state.get("iteration", 0) > 0:
        error_block = f"PREVIOUS VALIDATION FAILURE:\n{state['test_output']}"

    prompt = ChatPromptTemplate.from_messages([
        ("system", BUG_ANALYZER_SYSTEM),
        ("human", BUG_ANALYZER_USER),
    ])
    # LCEL chain — appears as a RunnableSequence in LangSmith.
    chain = prompt | get_llm() | StrOutputParser() | RunnableLambda(_parse_bug_list)

    bugs = chain.invoke({
        "patterns": patterns,
        "language": state.get("language", "python"),
        "code": code,
        "error_block": error_block,
    })
    return {"retrieved_patterns": patterns, "analysis": bugs}
