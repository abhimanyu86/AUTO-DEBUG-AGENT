"""TestRunner node — deterministic, no LLM.

Validates the patched code. By default it does a SAFE syntax check (compile),
which works for any snippet without needing a test suite. If the user supplied
their own test code, it runs that in a subprocess with a timeout.

The execution helpers are decorated as LangSmith "tool" runs so they show up
as distinct spans in the trace.

SECURITY NOTE: executing arbitrary code is dangerous. For a portfolio/demo this
runs locally on trusted input. In production, run inside a sandbox / container
with no network and a strict timeout — never execute untrusted user code raw.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap

from langsmith import traceable

from src.state import AgentState

TIMEOUT_SECONDS = 10


@traceable(run_type="tool", name="syntax_check")
def _syntax_check(code: str) -> tuple[bool, str]:
    try:
        compile(code, "<patched>", "exec")
        return True, "Syntax check passed: code compiles cleanly."
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"


@traceable(run_type="tool", name="run_tests_subprocess")
def _run_with_tests(code: str, test_code: str) -> tuple[bool, str]:
    script = code + "\n\n" + textwrap.dedent(test_code)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
        f.write(script)
        f.flush()
        try:
            proc = subprocess.run(
                [sys.executable, f.name],
                capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return False, f"Timed out after {TIMEOUT_SECONDS}s (possible infinite loop)."
    if proc.returncode == 0:
        return True, "Tests passed.\n" + proc.stdout
    return False, f"Tests failed (exit {proc.returncode}).\n{proc.stdout}\n{proc.stderr}"


def test_runner(state: AgentState) -> dict:
    code = state.get("patch") or state.get("code") or ""
    test_code = state.get("test_code")  # optional, set by UI if user provides tests

    if test_code:
        passed, output = _run_with_tests(code, test_code)
    else:
        passed, output = _syntax_check(code)

    return {
        "test_passed": passed,
        "test_output": output,
        "iteration": state.get("iteration", 0) + 1,
    }
