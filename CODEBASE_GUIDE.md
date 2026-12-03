# Codebase Guide

A map of this repository for a new senior ML engineer. Covers the services,
directories, and files — including code off the live request path.

Assumes familiarity with LangGraph and LLM agents. Start at **§2** if you just
need the request flow.

---

## 1. What this project is

A **deep agent**: a single orchestrating LLM that plans a task, picks specialist
sub-agents, runs them, verifies output, and answers. Dispatcher-orchestrator
shape, not a peer-to-peer mesh:

```
user → orchestrator (enhance + pick departments)
       ├── fanout  (all selected sub-agents, in parallel)
       └── responder (single, no departments found)

fanout → responder → answer
```

Three services, strict one-way dependency:

```
session_memory  ←  agent_orchestrator  →  tools_integration
```

- `session_memory` — stores/returns message history. Leaf; imports nothing.
- `agent_orchestrator` — owns the LangGraph, model client, and dispatch.
- `tools_integration` — owns every callable (built-in, MCP, A2A). Imports nothing
  from the other two services.

`CLAUDE.md` enforces this rule. Breaking it causes circular imports; several
modules use function-local imports on purpose.

---

## 1.5 Low-Level Design Diagram

### Core architecture

One compiled LangGraph state graph routes a turn through three nodes:
orchestrator → fanout → responder. Tool execution happens inside each
sub-agent's bounded ReAct loop, never at graph level.

```mermaid
graph TD
    User[User Request] --> Entry[CLI / Streamlit]
    Entry --> Graph[LangGraph StateGraph<br/>compiled once, cached]
    Graph --> Orch[Orchestrator<br/>JSON dispatcher, binds no tools]
    Orch -->|departments| Fanout[Fanout<br/>parallel department dispatch]
    Orch -->|none| Resp[Responder<br/>verify + aggregate + answer]
    Fanout --> Engine[SubAgentEngine<br/>batch by MAX_PARALLEL_TASKS]
    Engine --> Dept1[HR · tool_loop · workday_* MCP]
    Engine --> Dept2[Writer · tool_loop · read/write]
    Engine --> Dept3[A2A remote · HTTP, no local tokens]
    Dept1 --> Dispatch[ToolRegistry.dispatch<br/>validate → route by kind]
    Dept2 --> Dispatch
    Dept3 --> Dispatch
    Dispatch --> BuiltIn[Built-in tools]
    Dispatch --> MCP[(MCP servers<br/>external span: latency only)]
    Dispatch --> A2A[(A2A agents<br/>external span: latency only)]
    Fanout --> Resp
    Resp --> End[END · return AIMessage]
    Session[Session Memory<br/>shared MemorySaver] -.-> Graph
    Session -.-> Orch
```

### Graph execution flow

```mermaid
stateDiagram-v2
    [*] --> Orchestrator
    Orchestrator --> Fanout : departments present
    Orchestrator --> Responder : no departments
    Fanout --> Responder : results ready
    Responder --> [*]
```

### Observability span hierarchy

Every turn produces one request trace (`request_id` + `session_id`). Spans are
parented into a tree mirroring the call graph:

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

Span kinds: `llm`, `department`, `fanout`, `external_tool`, `chain`, `responder`,
`node` (catch-all).

---

## 2. How a request actually flows

**Step 0 — Entry point.** `main.py` (CLI) and `app.py` (Streamlit) both invoke:

```python
agent.invoke({"messages": [HumanMessage(content=prompt)]},
             config={"configurable": {"thread_id": ...}})
```

Only the new message is sent; history lives in the checkpointer keyed by
`thread_id`. There is no per-turn state to reset.

**Step 1 — Orchestrator node** (`graph.py::_local_orchestrator_node` →
`orchestrator.py::call_orchestrator`):

1. Reads `thread_id` from runtime config (not state), fetches the message
   window from `session_memory` (default 20, compressed if longer).
2. Asks the model for JSON: `{"enhanced_query": ..., "departments": [...]}`.
3. Validates departments against the live roster; falls back to `general`
   if empty.
4. Returns `next_message`, `enhanced_query`, `department_targets`.

**Step 2 — Conditional edge** (`routing.py::route_after_orchestrator`):
departments → `subagent_fanout`, otherwise → `responder`. No `tools` branch;
the router binds no tools.

**Step 3a — Fanout node** (`graph.py::_subagent_fanout_node`): passes department
names only to `SubAgentEngine().invoke_parallel(...)`. Each name resolves to a
`SubagentSpec` whose `skill` (`SKILL.md`) is the system prompt. No history or
tools cross this boundary — parallel branches cannot see each other's context.

**Step 3b — Responder node** (`graph.py::_responder_node`): verifies and
aggregates sub-agent results, or passes `next_message` through (unless it is
the dispatcher's JSON envelope), or answers "No answer available." Always
clears `subagent_results`/`next_message` so checkpointed state isn't replayed.

**Step 4 — END:** `fanout → responder → END`. No loop back to the orchestrator.

---

## 3. Repository layout

```
.
├── CODEBASE_GUIDE.md          ← this file
├── CLAUDE.md                  ← project rules for editors
├── AGENTS.md                  ← context injected into the agent's prompt
├── README.md                  ← user-facing setup
├── pyproject.toml             ← deps, ruff, mypy, pytest
├── agent.py                   ← 3-line re-export shim
├── main.py                    ← CLI (REPL, one-shot, --tools)
├── app.py                     ← Streamlit UI
├── src/
│   ├── config.py              ← env-var getters, read at call time
│   ├── types.py               ← ToolKind enum (local / mcp / a2a)
│   ├── utils.py               ← retry, transient classification, text extraction
│   ├── async_bridge.py        ← one event loop on a daemon thread
│   ├── observability.py       ← request-scoped tracing (§9)
│   └── services/
│       ├── session_memory/    ← checkpointer, window, compression
│       ├── agent_orchestrator/
│       │   ├── graph.py       ← compiled graph, 3 nodes
│       │   ├── orchestrator.py← dispatcher
│       │   ├── routing.py     ← one conditional edge
│       │   ├── state.py       ← AgentState TypedDict
│       │   ├── subagent_engine.py ← parallel department dispatch
│       │   ├── subagents.py   ← registry + run_department
│       │   ├── agent_factory.py ← model clients + DeepAgentTracer
│       │   ├── aggregator.py  ← merge department results
│       │   ├── verification.py← deterministic result check
│       │   └── memory.py      ← skill/AGENTS.md readers
│       └── tools_integration/
│           ├── tools.py       ← built-in tools (@tool)
│           ├── registry.py    ← ToolRegistry, dispatch entry point
│           ├── validation.py  ← payload contract
│           ├── discovery.py   ← scan skills/ and tools/
│           ├── relevance.py   ← 20 → 5 tool shortlist
│           ├── guardrails.py  ← filesystem containment
│           ├── mcp_client.py  ← MCP server tools
│           ├── a2a_client.py  ← remote A2A agents
│           ├── research_fetch.py ← SSRF-safe URL fetch
│           └── decorator.py   ← @tool_spec
├── skills/*/SKILL.md          ← 7 data-driven departments
├── tools/                     ← dynamic @tool files
├── tests/                     ← 384 tests
└── workspace/                 ← agent file output (samples)
```

Only `skills/` and `tools/` are data-driven at runtime. A new
`skills/<name>/SKILL.md` needs frontmatter `name` and `description`; the
description is what the dispatcher matches against.

---

## 4. Service: `session_memory`

Shared `MemorySaver` checkpointer via `get_saver()` (`checkpoint.py`). One
instance only — two savers silently lose history.

- `get_window(thread_id, max_messages=20)` — history as-is, or compressed.
- `compress_messages` — keeps recent 8 verbatim, summarizes the rest; never
  splits a tool call from its `ToolMessage`.

---

## 5. Service: `agent_orchestrator`

The largest service; owns the architecture.

- **`graph.py`** — compiles `START → orchestrator → fanout → responder → END`.
  `get_deep_agent()` caches the compiled graph; `reset_deep_agent()` rebuilds
  `SUBAGENTS` from `skills/`. Orchestrator node starts the observability
  request; responder ends it.
- **`orchestrator.py`** — `call_orchestrator()` builds the JSON dispatcher
  prompt, parses output leniently (first `{` … last `}`), validates
  departments, applies `general` fallback.
- **`routing.py`** — `route_after_orchestrator()`: departments → fanout,
  else responder.
- **`state.py`** — `Annotated` `TypedDict`; `messages` and `audit_log` append,
  everything else last-write-wins. No `iteration_count`/`max_iterations` in
  schema (that was the old top-level ReAct loop).
- **`subagent_engine.py`** — `invoke_parallel()` batches by
  `MAX_PARALLEL_TASKS` (default 4), runs via `asyncio.gather` + `to_thread`
  (blocking calls inside `async def` would serialize).
- **`subagents.py`** — `SUBAGENTS` registry from `skills/*/SKILL.md` plus
  `A2A_AGENTS` env var. `run_department()` wraps each department in an
  observability span and runs `run_tool_loop()` (bounded ReAct,
  `AGENT_MAX_ITERATIONS` default 25). `select_department_tools()`: SKILL.md
  allowlist → cap at 20 → LLM shortlist to 3-5.
- **`agent_factory.py`** — `get_model()` (OpenRouter-only active; fallback
  chain commented out), `DeepAgentTracer` callback, cache clearing.
- **`aggregator.py` / `verification.py`** — merge results; deterministic check
  (empty results, error strings, `/tmp/` paths, keyword overlap) — advisory,
  not a gate.

**Dependency rule:** `agent_orchestrator` imports down into
`tools_integration`, never up. `graph` → `orchestrator` → `agent_factory` cycle
is avoided by importing `get_model` function-locally in the graph node.

---

## 6. Service: `tools_integration`

Everything callable plus policy.

- **`tools.py`** — ~10 built-ins (`read_file`, `write_file`, `edit_file`,
  `list_files`, `search_files`, `fetch_url`, `internet_search`, `list_tools`,
  `write_todos`), all `@tool` with docstring-as-schema. Validate, return string
  on error. No `task` tool (deleted; it broke the one-way hierarchy).
- **`registry.py`** — `ToolRegistry` holds specs/callables/objects.
  `dispatch(name, args)` is the single execution entry: validate → check
  approval/role → route by `kind` (`local`/`mcp` at `invoke`, `a2a` serializes
  JSON). MCP/A2A calls wrapped in `external_tool_span` (latency only).
- **`validation.py`** — `normalize_schema` (dict → Pydantic), `validate_args`
  (reject, don't coerce), `prune_unset`.
- **`discovery.py` / `relevance.py`** — scan `skills/`/`tools/` for metadata;
  LLM shortlists tools by relevance (degrades to first-N on failure).
- **`mcp_client.py` / `a2a_client.py`** — MCP tools wrapped as sync
  `StructuredTool` (server-prefixed names); A2A fetches agent card, sends text,
  polls terminal states (5 min max). Trace id propagated in A2A metadata.
- **`guardrails.py`** — `validate_and_normalize_path` / `validate_read_path`.
  Reads: `AGENTS.md`, `workspace/`, `skills/`. Writes: `workspace/` only.
- **`research_fetch.py`** — SSRF-safe fetch: pinned IP, public-address check,
  max 5 redirects, no proxies, byte/timeout caps.

---

## 7. Shared top-level modules

- **`config.py`** — every getter reads env at call time. `AGENT_MAX_ITERATIONS`
  (25), `MAX_PARALLEL_TASKS` (4), `SUBAGENT_TIMEOUT_SECONDS` (600),
  `MCP_SERVERS`, `A2A_AGENTS`.
- **`utils.py`** — `invoke_with_retry` (blocking, exponential backoff on
  transient errors), `is_transient_error`, `get_message_text`.
- **`async_bridge.py`** — one event loop on a daemon thread; `run_sync()` for
  MCP/A2A from sync code.

---

## 8. Entry points

- **`agent.py`** — shim re-exporting `graph.get_deep_agent`.
- **`main.py`** — CLI: mints `cli-<uuid>`, loops or one-shot, `--tools`
  listing, `--debug` logging to `deep_agent.log`.
- **`app.py`** — Streamlit: `agent.stream(..., stream_mode="updates")`,
  sidebar governance/skills/audit/status panels, observability panel when
  `OBSERVABILITY=1`. State in `st.session_state`; one `thread_id` per session.

Rule for UIs: send only the new message; the checkpointer holds the rest.

---

## 9. Observability Framework

Request-scoped tracing in `src/observability.py`, gated by `OBSERVABILITY=1`.
No-op when disabled; call sites never branch on tracing state.

**Identifiers:** `request_id` (one user message/turn), `session_id` (the
`thread_id` conversation).

**Coverage by layer:**

| Layer | What is recorded |
|---|---|
| Orchestrator node | `start_request(thread_id)` mints the request id |
| Fanout node | `fanout` span with department list |
| Department sub-agents | `department` span: name, kind, allowed/shortlisted tools, tokens, cost, writes |
| LLM calls | `llm` span via `DeepAgentTracer`: input/output tokens, model, provider, `cost_usd` |
| External tools | `external_tool` span at `registry.dispatch`: MCP/A2A latency + status only |
| Responder node | `responder` span, then `end_request()` closes the turn |

Spans use `contextvars.ContextVar`, so the request id flows across
`asyncio.to_thread` boundaries without being passed through graph state.
Trace is never stored in checkpointed `AgentState`.

**Export:** `OBSERVABILITY_EXPORT_PATH` writes JSON/JSONL per request;
`OBSERVABILITY_OTLP_ENDPOINT` posts protobuf-JSON via `httpx` (no SDK);
`OBSERVABILITY_EXPORT_UNIQUE=1` prevents file interleaving.

**Analysis:** `analyze_request()` rolls a request into summary, performance,
tool usage, error analysis, per-department rollup, and bottlenecks
(`OBSERVABILITY_BOTTLENECK_MS`, default 5000 ms). `get_session_summary()`
folds a whole conversation.

**Cost:** `estimate_cost(provider, model, in, out)` with built-in prices
(anthropic claude-3-5-sonnet $3/$15, openai gpt-4o $2.5/$10, google gemini-2.0
$0.15/$0.60, ollama $0/$0 per 1K); env overrides via
`OBSERVABILITY_PRICE_<PROVIDER>_<MODEL>_INPUT|OUTPUT`.

**UI:** Streamlit observability panel shows last request, LLM calls/tokens/cost,
per-department cost, bottlenecks, and an indented span tree.

**Constraints:** single-flight contract (one turn at a time per process), no
state fields added, dependency-free OTLP exporter.

---

## 10. Configuration reference

| Variable | Default | Effect |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | model fallback (commented chain) |
| `OPENROUTER_API_KEY` | — | required for active OpenRouter model |
| `OPENROUTER_MODEL` | — | required model id |
| `OPENAI_API_KEY` | — | model fallback (commented chain) |
| `GOOGLE_API_KEY` | — | model fallback (commented chain) |
| `TAVILY_API_KEY` | — | `internet_search` tool |
| `OBSERVABILITY` | off | `=1` enables tracing |
| `AGENT_MAX_ITERATIONS` | 25 | per-sub-agent ReAct budget |
| `MAX_PARALLEL_TASKS` | 4 | fanout concurrency cap |
| `SUBAGENT_TIMEOUT_SECONDS` | 600 | per-batch wall-clock guard |
| `MCP_SERVERS` | `{}` | JSON server connections |
| `A2A_AGENTS` | `{}` | JSON remote agents; restart to change |
| `OBSERVABILITY_EXPORT_PATH` | — | trace file path |
| `OBSERVABILITY_OTLP_ENDPOINT` | — | OTLP collector base URL |

---

## 11. Tests

384 tests, `testpaths=["tests"]`, `pythonpath=["."]`. Layout mirrors `src/`.

Key infrastructure: `tests/fake_models.py::ScriptedChatModel` — one shared
instance that identifies the caller by scanning message role substrings; its
`counts` dict asserts call counts. `tests/fixtures/mcp_server.py` spins a real
MCP server for `test_mcp_live.py`; everything else fakes the transport.

Baseline: 384 pass, 0 fail. `uv run ruff check .` clean. mypy has 9 pre-existing
errors in 4 files. `tests/test_observability.py` has 59 tests covering the
observability framework.

---

## 12. Gotchas

- **Memory appears broken but nothing errors:** two `MemorySaver` instances.
  All access through `session_memory.checkpoint.get_saver()`.
- **Dispatcher sees empty conversation:** `thread_id` comes from
  `config["configurable"]["thread_id"]`, not state — only the orchestrator node
  reads it.
- **`asyncio.gather` is not serial:** blocking calls inside `async def`
  serialize the batch; `invoke_with_retry` runs via `asyncio.to_thread`.
- **`subagent_results` must be cleared by the responder:** it is checkpointed
  state; a leftover value replays as the next turn's answer.
- **Do not put a per-turn counter in parent state:** the shipped bug did this
  (`iteration_count`) and broke turn 2 of every conversation. Iteration budgets
  live only inside sub-agent ReAct loops.
- **`A2A_AGENTS` changes need a restart:** `SUBAGENTS` is built at import time.
- **Two `load_mcp_tools`/`call_a2a_agent`:** package `__init__` exports bridge
  versions; `tools.py` uses client versions. They cache separately.

---

## 13. Where things were

Phase 3 rewrite replaced a long-plan orchestrator (plan/critic/reflection
passes) with a JSON dispatcher + fanout. Deleted: `plan.py`, `review.py`,
`tools_integration/rag.py`, the `task` tool, and the top-level ReAct loop.
Residue (`review_verdict` field, tracer role names, `get_system_prompt`) is a
scar from that removal, not a mistake.
