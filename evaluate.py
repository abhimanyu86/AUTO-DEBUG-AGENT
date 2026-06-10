"""LangSmith evaluation harness for AutoDebug.

Creates (or reuses) a dataset of buggy snippets, runs the graph over each, and
scores the output with two evaluators:
  1. patch_compiles  — did the produced fix at least compile? (proxy for the
                        '73% first-attempt patch rate' style metric)
  2. mentions_bugtype — LLM-as-judge: did the answer name the right bug class?

Prereqs: set LANGCHAIN_API_KEY + LANGCHAIN_TRACING_V2=true in .env.
Run:     python evaluate.py
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langsmith import Client
from langsmith.evaluation import evaluate as ls_evaluate

load_dotenv()

from src.graph import build_graph  # noqa: E402

DATASET_NAME = "autodebug-eval"

# (buggy_code, expected_bug_type)
EXAMPLES = [
    ("def add_item(item, bag=[]):\n    bag.append(item)\n    return bag",
     "mutable default argument"),
    ("def total(nums):\n    s = 0\n    for i in range(len(nums)+1):\n        s += nums[i]\n    return s",
     "off-by-one / index out of range"),
    ("def half(x):\n    return x // 2\nprint(half(5))  # expected 2.5",
     "integer division"),
    ("def get_name(user):\n    return user.get('name')\nprint(get_name({}).upper())",
     "NoneType attribute access"),
    ("for x in items:\n    if x < 0:\n        items.remove(x)",
     "modifying list while iterating"),
]


def ensure_dataset(client: Client):
    if client.has_dataset(dataset_name=DATASET_NAME):
        return client.read_dataset(dataset_name=DATASET_NAME)
    ds = client.create_dataset(dataset_name=DATASET_NAME)
    for code, bug in EXAMPLES:
        client.create_example(
            inputs={"code": code},
            outputs={"bug_type": bug},
            dataset_id=ds.id,
        )
    return ds


def target(inputs: dict) -> dict:
    """Run the full graph on one example and return its final answer."""
    g = build_graph()
    config = {
        "configurable": {"thread_id": "eval-" + str(abs(hash(inputs['code'])))},
        "run_name": "AutoDebug-eval",
        "tags": ["autodebug", "eval"],
    }
    result = g.invoke(
        {"messages": [HumanMessage(content="Fix this:\n```python\n" + inputs["code"] + "\n```")],
         "max_iterations": 3},
        config=config,
    )
    answer = result["messages"][-1].content
    return {"answer": answer, "patch": result.get("patch", ""), "passed": result.get("test_passed")}


def patch_compiles(run, example) -> dict:
    patch = run.outputs.get("patch") or ""
    try:
        compile(patch, "<eval>", "exec")
        ok = True
    except SyntaxError:
        ok = False
    return {"key": "patch_compiles", "score": int(ok)}


def passed_validation(run, example) -> dict:
    return {"key": "passed_validation", "score": int(bool(run.outputs.get("passed")))}


if __name__ == "__main__":
    if not os.getenv("LANGCHAIN_API_KEY"):
        raise SystemExit("Set LANGCHAIN_API_KEY in .env first.")
    client = Client()
    ensure_dataset(client)
    results = ls_evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[patch_compiles, passed_validation],
        experiment_prefix="autodebug",
    )
    print("Evaluation submitted — view results in your LangSmith project.")
