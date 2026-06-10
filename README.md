# AutoDebug Agent — Autonomous Code Repair

A LangGraph multi-agent system that takes buggy code and runs an autonomous
**detect → reason → fix → validate** loop, served through a streaming Streamlit
chat UI with conversation memory, RAG grounding, and LangSmith evaluation.

## Architecture

```
FastAPI/Streamlit  ──>  LangGraph orchestrator
                          │
        ┌─────────────────┼─────────────────────────────┐
   CodeReader   →   BugAnalyzer   →   PatchWriter   →   TestRunner
   (AST, no LLM)   (LLM + RAG)        (LLM)             (validate, no LLM)
                          │                                  │
                    FAISS bug-pattern KB            fail → retry (≤3)
                          │                                  │
                          └──────────────>  Responder (streams answer)
```

- **CodeReader / TestRunner** are deterministic Python (parse AST / run checks) — no LLM.
- **BugAnalyzer / PatchWriter** use the LLM; the backend (Claude / GPT-4o / Ollama)
  is swappable from a single line in `config.yaml`.
- **RAG** grounds the analysis in a curated bug-pattern knowledge base (FAISS +
  local HuggingFace embeddings) — reduces hallucinated fixes vs single-shot.
  Default backend is Groq (free, no credit card); embeddings run locally on CPU.
- **Memory** comes from LangGraph's `MemorySaver` checkpointer keyed by `thread_id`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill in your keys
python -m src.rag.vector_store   # build the FAISS index once
streamlit run app.py
```

## Switch LLM backend

Edit `config.yaml`:

```yaml
llm:
  provider: openai      # anthropic | openai | ollama
  model: gpt-4o
```

## Evaluate with LangSmith

```bash
python evaluate.py        # builds a dataset, runs the graph, scores it
```

Open your LangSmith project to see traces and metrics (patch-compiles rate,
validation-passed rate).

## Layout

```
autodebug-agent/
├── app.py                 # Streamlit chat UI (streaming + memory + node progress)
├── evaluate.py            # LangSmith evaluation harness
├── config.yaml            # LLM / embeddings / RAG / graph settings
├── requirements.txt
├── .env.example
└── src/
    ├── state.py           # AgentState (shared graph state + message memory)
    ├── llm_factory.py     # swappable LLM + embeddings from config
    ├── prompts.py         # all prompt templates
    ├── graph.py           # LangGraph wiring: nodes, edges, retry loop
    ├── rag/
    │   ├── knowledge_base.py  # seed bug patterns (the RAG data)
    │   └── vector_store.py    # FAISS build / load / retrieve
    └── agents/
        ├── code_reader.py
        ├── bug_analyzer.py
        ├── patch_writer.py
        ├── test_runner.py
        └── responder.py
```

## Security note

`test_runner.py` can execute code. It defaults to a safe syntax-only check.
If you pass a user-supplied test suite it runs in a subprocess with a timeout —
for production, sandbox this in a container with no network access. Never run
untrusted code unsandboxed.
