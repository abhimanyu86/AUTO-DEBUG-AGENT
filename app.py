"""Streamlit chat UI for AutoDebug.

Features:
  - Persistent conversations : SqliteSaver stores message history per thread_id
                               on disk; the sidebar lists past chats by title and
                               lets you resume any of them after a restart.
  - Auto-named chats         : the first message of a new thread triggers one LLM
                               call (generate_title) that names + saves the chat.
  - Streaming responses      : responder tokens stream live via stream_mode.
  - Live node progress       : 'updates' stream shows which agent is running.
  - LangSmith tracing        : every node / tool / LLM call is @traceable.

Run:  streamlit run app.py
"""
from __future__ import annotations

import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

load_dotenv()

from src.graph import graph  # noqa: E402  (after load_dotenv so keys are set)
from src.conversation_store import (  # noqa: E402
    generate_title, get_title, list_conversations, touch_conversation, upsert_conversation,
)

st.set_page_config(page_title="AutoDebug Agent", page_icon="🛠️", layout="centered")
st.title("🛠️ AutoDebug Agent")
st.caption("Autonomous code repair — detect → reason → fix → validate")


def load_history(thread_id: str) -> list[tuple[str, str]]:
    """Rebuild the visible transcript for a thread from the persistent checkpointer."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    msgs = snapshot.values.get("messages", []) if snapshot and snapshot.values else []
    out = []
    for m in msgs:
        if isinstance(m, HumanMessage):
            out.append(("user", m.content))
        elif isinstance(m, AIMessage) and m.content:
            out.append(("assistant", m.content))
    return out


# --- session state ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "history" not in st.session_state:
    st.session_state.history = []

# --- sidebar: new chat + persistent conversation list ---
with st.sidebar:
    if st.button("➕ New conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.subheader("Conversations")
    for conv in list_conversations():
        is_active = conv["thread_id"] == st.session_state.thread_id
        label = ("• " if is_active else "") + conv["title"]
        if st.button(label, key=conv["thread_id"], use_container_width=True):
            st.session_state.thread_id = conv["thread_id"]
            st.session_state.history = load_history(conv["thread_id"])
            st.rerun()

    st.divider()
    st.caption(f"Active thread: `{st.session_state.thread_id[:8]}`")
    st.caption("Paste buggy code (optionally in a ``` fence). Ask follow-ups in "
               "plain text — history is saved and survives restarts.")

# --- render transcript ---
for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

# --- handle a new turn ---
prompt = st.chat_input("Paste code to debug, or ask a follow-up...")
if prompt:
    is_first_turn = len(st.session_state.history) == 0
    st.session_state.history.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    config = {
        "configurable": {"thread_id": st.session_state.thread_id},
        "run_name": "AutoDebug",
        "tags": ["autodebug", "debug-run"],
    }
    inputs = {"messages": [HumanMessage(content=prompt)], "max_iterations": 3}

    with st.chat_message("assistant"):
        status = st.status("Running pipeline...", expanded=True)
        placeholder = st.empty()
        streamed = ""

        for mode, chunk in graph.stream(
            inputs, config=config, stream_mode=["updates", "messages"]
        ):
            if mode == "updates":
                for node_name in chunk:
                    label = {
                        "code_reader": "📖 CodeReader — parsing code",
                        "bug_analyzer": "🔍 BugAnalyzer — finding all bugs (RAG-grounded)",
                        "patch_writer": "✍️ PatchWriter — fixing every bug",
                        "test_runner": "✅ TestRunner — validating",
                        "responder": "💬 Composing answer",
                    }.get(node_name, node_name)
                    status.update(label=label)
            elif mode == "messages":
                msg_chunk, meta = chunk
                if meta.get("langgraph_node") == "responder" and msg_chunk.content:
                    streamed += msg_chunk.content
                    placeholder.markdown(streamed)

        status.update(label="Done", state="complete", expanded=False)

    st.session_state.history.append(("assistant", streamed))

    # Name + persist the conversation on its first turn; bump it otherwise.
    if is_first_turn:
        title = generate_title(prompt)
        upsert_conversation(st.session_state.thread_id, title)
        st.rerun()   # refresh sidebar so the new title appears
    else:
        touch_conversation(st.session_state.thread_id)
