# Deep Agent — Modular LangGraph Architecture

![Architecture](https://img.shields.io/badge/LangGraph-Stateful-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-384-passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.10+-blue)

A production-grade **Deep Agent** built with LangChain and LangGraph. One
orchestrator LLM routes each request to specialist department sub-agents, which
run their own tool loops in parallel and return grounded answers.

---

## 🌟 Why This Architecture?

Standard LLM implementations blur tool use, planning, and answering into one
context window. The Deep Agent separates them:

| Principle | What it means |
|---|---|
| **One-way hierarchy** | `orchestrator → sub-agent → tool`. The orchestrator is a pure router — it enhances the query and names departments, binds no tools, runs once per turn. |
| **Context isolation** | Each department sees only the enhanced query, its `SKILL.md` prompt, and 3-5 tools shortlisted for this query. Parallel branches cannot see or corrupt each other. |
| **Governance** | Token spend and file writes fold into the parent audit trail; writes are sandboxed to `./workspace`; reads use a default-deny allowlist. |
| **Extensibility** | Drop a `SKILL.md` into `skills/` or a `@tool` into `tools/`; attach MCP servers and A2A agents via config. |

---

## 🏗️ Architecture

The system is a stateful LangGraph state machine with three nodes and one direction:

```mermaid
graph TD
    Start([START]) --> Orch[Orchestrator<br/>JSON dispatcher · binds no tools]
    Orch -->|departments found| Fanout[Fanout<br/>parallel department dispatch]
    Orch -->|no departments| Resp[Responder<br/>verify + aggregate + answer]
    Fanout --> Resp
    Resp --> End([END])
```

**Flow:**

1. **Orchestrator** — one LLM call. Reads the message window from `session_memory`, restates the request (`enhanced_query`), and names departments (`department_targets`) as JSON `{enhanced_query, departments}`. Invented names are dropped; an unusable reply falls back to the `general` catch-all.
2. **Fanout** — runs each named department concurrently (`asyncio.gather`, batches of `MAX_PARALLEL_TASKS`), each under one shared wall-clock deadline (`SUBAGENT_TIMEOUT_SECONDS`). A failing department becomes an error string — it never drops siblings' results.
3. **Responder** — verifies output with deterministic checks, aggregates multi-department results under `## <name>` headers, delivers the answer, and clears staging channels so nothing leaks into the next turn.

The graph is **acyclic** — fanout feeds the responder directly. No second router call re-decides an already-routed query.

---

## 🔄 Observability Span Hierarchy

Every turn produces one request trace (`request_id` + `session_id`). Spans are parented into a tree mirroring the call graph:

```mermaid
graph TD
    Request[Request Trace<br/>request_id + session_id]
    Request --> OrchSpan[orchestrator · node · LLM call]
    Request --> FanoutSpan[subagent_fanout · fanout · departments]
    FanoutSpan --> DeptHR[department: hr]
    FanoutSpan --> DeptW[department: writer]
    FanoutSpan --> DeptA[department: sales · A2A]
    DeptHR --> LLMHR[llm · tokens + cost]
    DeptHR --> T1[external_tool · latency only]
    DeptW --> LLMW[llm]
    DeptA --> T2[external_tool · A2A · latency only]
    Request --> RespSpan[responder · responder · verify + aggregate]
```

Spans: `llm`, `department`, `fanout`, `external_tool`, `chain`, `responder`, `node`.
Enabled via `OBSERVABILITY=1`. Exports JSON/JSONL or OTLP/HTTP.

---

## 🔌 External Integrations

**MCP servers** — set `MCP_SERVERS` to a JSON object; tools load into `get_all_tools()` alongside built-ins. Read at call time; bridged to the sync graph via `src/async_bridge.py`.

**A2A agents** — set `A2A_AGENTS` to a JSON object of remote agents; each becomes a `kind="a2a"` department. Read at import time — restart to change.

```dotenv
MCP_SERVERS='{"math": {"transport": "stdio", "command": "python", "args": ["/abs/server.py"]}}'
A2A_AGENTS='{"remote_researcher": {"url": "http://localhost:9999"}}'
```

---

## 🗺️ Module Reference

| File | Role |
|------|------|
| `agent.py` | Thin facade — re-exports `get_deep_agent()` |
| `main.py` | CLI — REPL, one-shot query, `--tools` listing |
| `app.py` | Streamlit UI — chat, audit log, skills, workspace files |
| `src/services/agent_orchestrator/graph.py` | Graph compilation — 3 nodes, 1 direction |
| `src/services/agent_orchestrator/orchestrator.py` | The router — dispatcher prompt, JSON parsing, validation |
| `src/services/agent_orchestrator/routing.py` | Conditional edge out of the router |
| `src/services/agent_orchestrator/state.py` | `AgentState` TypedDict (no iteration counter) |
| `src/services/agent_orchestrator/subagents.py` | `SUBAGENTS` registry, tool shortlisting, ReAct loop |
| `src/services/agent_orchestrator/subagent_engine.py` | Parallel department batching |
| `src/services/agent_orchestrator/agent_factory.py` | Model selection + caching, observability tracer |
| `src/services/agent_orchestrator/aggregator.py` | Merge department results |
| `src/services/agent_orchestrator/verification.py` | Deterministic checks on fanout output |
| `src/services/session_memory/` | Shared `MemorySaver`, message window, compression |
| `src/services/tools_integration/tools.py` | Built-in tools, dynamic loader, tool precedence |
| `src/services/tools_integration/registry.py` | `ToolRegistry.dispatch` — single execution surface |
| `src/services/tools_integration/guardrails.py` | Path validation — write sandbox + read allowlist |
| `src/services/tools_integration/mcp_client.py` | MCP server tool loading |
| `src/services/tools_integration/a2a_client.py` | A2A remote-agent calls |
| `src/config.py` | Budgets/limits, read from env at call time |
| `skills/` | `SKILL.md` per department — prompt + tool allowlist |
| `tools/` | Custom dynamically-loaded LangChain tools |

---

## 🚀 Getting Started

### Prerequisites

- [uv](https://github.com/astral-sh/uv)
- At least one LLM provider key: Anthropic, OpenRouter, OpenAI, or Google (Ollama for local)
- Tavily API key (web search — used by `research` and `marketing`)

### Setup

```bash
# 1. Install dependencies
uv sync --extra dev
uv sync --extra ui

# 2. Create .env in the repo root
```

```dotenv
ANTHROPIC_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
```

### Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` | — | Active model provider (required) |
| `TAVILY_API_KEY` | — | Web search tool |
| `AGENT_MAX_ITERATIONS` | `25` | Per-sub-agent ReAct turn budget |
| `MAX_PARALLEL_TASKS` | `4` | Concurrent sub-agent departments |
| `SUBAGENT_TIMEOUT_SECONDS` | `600` | Deadline per parallel batch |
| `OBSERVABILITY=1` | off | Attach `DeepAgentTracer` to all models |
| `MCP_SERVERS` | — | JSON object of MCP servers |
| `A2A_AGENTS` | — | JSON object of remote agents |

Model provider priority: **Anthropic → OpenRouter → OpenAI → Google → Ollama** (first key present wins).

### Running

**CLI REPL:**
```bash
uv run python main.py
```

**One-shot query:**
```bash
uv run python main.py "What are the leave policies?"
```

**Streamlit UI:**
```bash
uv run streamlit run app.py
```

**Programmatically:**

```python
from langchain_core.messages import HumanMessage
from agent import get_deep_agent

agent = get_deep_agent()
config = {"configurable": {"thread_id": "my-thread"}}

result = agent.invoke(
    {"messages": [HumanMessage(content="Research AI agents and draft a blog post.")]},
    config=config,
)
```

> Pass only the new message — history comes from the checkpointer keyed by `thread_id`. No per-turn state to reset.

---

## ➕ Adding a Department

Create `skills/<name>/SKILL.md`:

```markdown
---
name: my_skill
description: >
  One-sentence description the ROUTER uses to decide when to route here.
allowed-tools: internet_search, fetch_url, read_file, write_file
parallelizable: true
---

# My Skill

## Instructions
1. Step one...
2. Step two...
```

Call `reset_deep_agent()` after adding one in a running process. Names are deduplicated — first in sorted directory order wins.

---

## ➕ Adding a Tool

Drop a Python file into `tools/`:

```python
from langchain_core.tools import tool

@tool
def my_tool(query: str) -> str:
    """What the tool does — the docstring IS the schema the model sees."""
    ...
```

Stack `@tool_spec(name=..., risk_level=...)` underneath `@tool` to declare metadata (see `tools/sample_tool.py`).

---

## 🧪 Testing & Development

```bash
uv run pytest          # 384 tests — no API keys or network needed
uv run ruff check .    # lint
uv run mypy src        # type check
uv run python main.py  # CLI REPL
```

Tests use `tests/fake_models.py::ScriptedChatModel`, a deterministic fake LLM. `tests/test_mcp_live.py` runs a real MCP server; everything else fakes the transport.

For the full architectural map and debugging gotchas, see [CODEBASE_GUIDE.md](CODEBASE_GUIDE.md).

---
