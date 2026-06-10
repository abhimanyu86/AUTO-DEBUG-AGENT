"""Seed knowledge base of common bug patterns.

This is the data that makes RAG meaningful. Each entry is a known bug
signature -> root cause -> canonical fix. The BugAnalyzer retrieves the most
similar entries and uses them as grounding, which is what reduces hallucinated
fixes versus a single-shot prompt.

In production you'd grow this from real incident history, linters, and
post-mortems. Here we ship a starter set so the system works out of the box.
"""

BUG_PATTERNS: list[dict] = [
    {
        "id": "mutable-default-arg",
        "pattern": "Function uses a mutable object (list/dict) as a default argument value, "
                   "causing state to leak across calls.",
        "root_cause": "Default args are evaluated once at definition time, so the same "
                      "object is shared between every call.",
        "fix": "Use None as the default and create the object inside the function body.",
    },
    {
        "id": "off-by-one-range",
        "pattern": "Loop or slice index is off by one, missing the last element or going "
                   "out of bounds.",
        "root_cause": "range(n) stops at n-1; inclusive bounds need range(n+1) or len-aware indexing.",
        "fix": "Adjust the range/slice bounds; prefer iterating the sequence directly.",
    },
    {
        "id": "integer-division",
        "pattern": "Unexpected truncation or zero result from division.",
        "root_cause": "Using // (floor division) or integer operands where float result is expected.",
        "fix": "Use / for true division or cast an operand to float.",
    },
    {
        "id": "none-attribute-access",
        "pattern": "AttributeError: 'NoneType' object has no attribute X.",
        "root_cause": "A function returned None (often a missing return statement) and the "
                      "caller used the result directly.",
        "fix": "Add the missing return, or guard against None before access.",
    },
    {
        "id": "dict-keyerror",
        "pattern": "KeyError when accessing a dictionary key that may not exist.",
        "root_cause": "Direct d[key] access on a possibly-absent key.",
        "fix": "Use d.get(key, default) or check membership with `in` first.",
    },
    {
        "id": "modify-list-while-iterating",
        "pattern": "Skipped elements or RuntimeError when removing items from a list inside "
                   "a for-loop over the same list.",
        "root_cause": "Mutating a collection while iterating shifts indices under the iterator.",
        "fix": "Iterate over a copy (list(x)) or build a new filtered list.",
    },
    {
        "id": "unhandled-exception-flow",
        "pattern": "A try/except swallows the exception too broadly and hides the real error.",
        "root_cause": "Bare `except:` or `except Exception` catches everything, masking bugs.",
        "fix": "Catch the specific exception type and let unexpected ones propagate.",
    },
    {
        "id": "async-not-awaited",
        "pattern": "A coroutine is called but never awaited, so it never runs.",
        "root_cause": "Calling an async function returns a coroutine object; it must be awaited.",
        "fix": "await the coroutine, or schedule it with asyncio.create_task / gather.",
    },
    {
        "id": "string-vs-number",
        "pattern": "Concatenation or comparison fails because a value is a string when a "
                   "number was expected (often from input() or JSON).",
        "root_cause": "Input is read as str; arithmetic or numeric comparison then misbehaves.",
        "fix": "Cast with int()/float() before numeric operations.",
    },
    {
        "id": "shadowed-builtin",
        "pattern": "A variable named like a builtin (list, dict, sum, id) breaks later use.",
        "root_cause": "Reassigning a builtin name shadows it for the rest of the scope.",
        "fix": "Rename the variable to something descriptive.",
    },
]


def pattern_to_document(p: dict) -> str:
    """Flatten a pattern into a single searchable text block."""
    return (
        f"BUG TYPE: {p['id']}\n"
        f"PATTERN: {p['pattern']}\n"
        f"ROOT CAUSE: {p['root_cause']}\n"
        f"FIX: {p['fix']}"
    )
