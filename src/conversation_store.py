"""Persistent conversation metadata (titles) + LLM-based auto-naming.

LangGraph's SqliteSaver persists the *message history* per thread_id. This
module persists the human-friendly *title* for each thread in the same SQLite
file, so the sidebar can list past conversations across restarts.

generate_title() makes one cheap LLM call to name a conversation from its first
message; it's @traceable so the naming call is visible in LangSmith too.
"""
from __future__ import annotations

import pathlib
import sqlite3
import time

from langchain_core.messages import SystemMessage, HumanMessage
from langsmith import traceable

from src.llm_factory import get_llm
from src.prompts import TITLE_SYSTEM

DB_PATH = pathlib.Path("./autodebug.sqlite")


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS conversations (
               thread_id  TEXT PRIMARY KEY,
               title      TEXT NOT NULL,
               updated_at REAL NOT NULL
           )"""
    )
    conn.commit()
    return conn


def upsert_conversation(thread_id: str, title: str) -> None:
    conn = _conn()
    conn.execute(
        """INSERT INTO conversations (thread_id, title, updated_at)
           VALUES (?, ?, ?)
           ON CONFLICT(thread_id) DO UPDATE SET title=excluded.title,
                                                updated_at=excluded.updated_at""",
        (thread_id, title, time.time()),
    )
    conn.commit()
    conn.close()


def touch_conversation(thread_id: str) -> None:
    """Bump updated_at so active threads sort to the top."""
    conn = _conn()
    conn.execute("UPDATE conversations SET updated_at=? WHERE thread_id=?",
                 (time.time(), thread_id))
    conn.commit()
    conn.close()


def get_title(thread_id: str) -> str | None:
    conn = _conn()
    row = conn.execute("SELECT title FROM conversations WHERE thread_id=?",
                       (thread_id,)).fetchone()
    conn.close()
    return row[0] if row else None


def list_conversations() -> list[dict]:
    """Most-recently-updated first."""
    conn = _conn()
    rows = conn.execute(
        "SELECT thread_id, title FROM conversations ORDER BY updated_at DESC"
    ).fetchall()
    conn.close()
    return [{"thread_id": r[0], "title": r[1]} for r in rows]


@traceable(run_type="chain", name="generate_conversation_title")
def generate_title(first_message: str) -> str:
    llm = get_llm()
    resp = llm.invoke([
        SystemMessage(content=TITLE_SYSTEM),
        HumanMessage(content=first_message[:1000]),
    ])
    title = resp.content.strip().strip('"').strip()
    return title[:60] if title else "New conversation"
