# Research Analyst Agent

An autonomous, tool-using agent that answers business questions by planning a
multi-step investigation, executing tools (SQL, document search, web search,
and Python analysis), critiquing its own progress and self-correcting when a
step fails, then synthesizing an executive-ready report. Built on LangGraph
with a Gemini (or local Ollama) reasoning model and local embeddings.

## What it does

Given a question like *"Why did South region sales drop in Q3 2025?"*, the
agent:

1. **Plans** a 3-5 step investigation as structured JSON.
2. **Executes** each step against the right tool (query the database, search
   internal docs, run a calculation, search the web).
3. **Critiques** every result and decides whether to continue, revise the
   plan (self-correct), or finish early once it has enough evidence.
4. **Synthesizes** a report with a headline finding, supporting evidence
   tied to each step, and concrete recommendations.

The Streamlit UI streams the agent's full reasoning trace live — the plan,
each tool call and its result, and every critic decision — alongside the
final report. Seeing the agent *think and correct itself* is the point, not
just the answer.

## Architecture

```
question
   |
planner            builds a JSON plan (3-5 steps)
   |
tool_executor  <-------------------.   runs one step against one tool
   |                               |     (sql_query / python_analysis /
critic                             |      internal_docs_search / web_search)
   |  continue --> advance_step ---'
   |
   |  replan   --> replan ---------'   revises the remaining plan, re-executes
   |
   `  complete --> synthesizer         writes the final report
                       |
                   final_report
```

- **Planner / Critic / Synthesizer** are LLM calls. Everything else is
  plain Python control flow.
- **The critic runs after every step** and is the mechanism behind
  self-correction: a failed or empty result routes to `replan`, which
  rewrites the remaining steps and re-enters the executor. A `max_replans`
  guard prevents infinite loops.
- **State is a single shared object** (`graph/state.py`). The UI renders the
  entire trace just by reading it after each step — this is also the raw
  material for an evaluation harness.

## Tech stack

| Layer          | Choice                                              |
|----------------|-----------------------------------------------------|
| Orchestration  | LangGraph state machine                             |
| Reasoning LLM  | Gemini via API (default) or local Ollama            |
| Embeddings     | Local Ollama (`nomic-embed-text`) — free, private   |
| Database       | DuckDB (embedded, file-based)                        |
| Vector store   | FAISS (local)                                        |
| UI             | Streamlit with a live streaming trace panel          |

## Tools

| Tool                    | Purpose                                             |
|-------------------------|-----------------------------------------------------|
| `sql_query`             | Read-only SQL against the DuckDB business database  |
| `python_analysis`       | Sandboxed pandas/matplotlib for calcs and charts    |
| `internal_docs_search`  | RAG over internal notes/postmortems (FAISS)         |
| `web_search`            | Public web search for external context              |

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt
# (Windows: python -m pip install -r requirements.txt)

# 2. Embeddings run locally via Ollama -- pull the embedding model
ollama pull nomic-embed-text

# 3. Generate the sample business database
cd data && python generate_sample_data.py && cd ..

# 4. Build the internal-docs vector index
python tools/rag_tool.py --build

# 5. Launch
streamlit run ui/app.py
# (Windows: python -m streamlit run ui/app.py)
```

### Reasoning model

By default the agent uses Gemini via API. Get a free key at
https://aistudio.google.com/apikey and paste it into the sidebar field when
the app loads (no environment variable needed).

- The default model is set in `graph/nodes.py` via `MODEL_NAME`. Free-tier
  daily request quotas vary by model and by account; if you hit a
  `RESOURCE_EXHAUSTED` (429) error, either wait for the quota to reset
  (midnight Pacific) or switch `MODEL_NAME` to a different Gemini model
  (quotas are per-model).
- To run fully local and quota-free instead, swap the LLM in `graph/nodes.py`
  from `ChatGoogleGenerativeAI` to `ChatOllama` (`langchain_ollama`) and set
  `MODEL_NAME` to a pulled Ollama model such as `qwen3:8b`.

## Demo script

The sample dataset has a discoverable story baked in: South region
"Widget Lite" sales collapse in Q3 2025 because paid marketing spend for
that region was cut — a fact documented in an internal note the RAG tool can
retrieve.

1. Ask: **"Why did South region sales drop in Q3 2025?"**
2. Watch the agent query sales, notice the drop, check marketing spend,
   find the internal note explaining the budget reallocation, and tie cause
   to effect in its report.
3. If a step returns a narrow or empty result, watch the critic trigger a
   **replan** — that self-correction moment is the strongest thing to show.

## Changing the dataset

To analyze different data, replace the tables in `data/business.duckdb`
(via `generate_sample_data.py` or by loading your own CSV/Excel into DuckDB)
and — critically — update `SCHEMA_DESCRIPTION` in `tools/sql_tool.py` to
match. The planner only knows what columns exist from that description; if it
is stale, the agent will write SQL against columns that don't exist. If you
change table names, also update `_load_tables()` in
`tools/python_analysis_tool.py`.

## Project structure

```
data/
  generate_sample_data.py   builds business.duckdb (sales, marketing_spend, customers)
  internal_docs/            markdown docs indexed by the RAG tool
tools/
  sql_tool.py               read-only SQL over DuckDB + schema description
  web_search_tool.py        web search (DuckDuckGo default, Tavily optional)
  rag_tool.py               FAISS + Ollama embeddings over internal docs
  python_analysis_tool.py   sandboxed pandas/matplotlib execution
graph/
  state.py                  shared AgentState (holds the full trace)
  nodes.py                  planner / executor / critic / replan / synthesizer
  build_graph.py            wires the nodes into the LangGraph state machine
ui/
  app.py                    Streamlit UI with live streaming trace panel
```

## Known limitations

- **Steps run sequentially** — no parallel tool execution, even for
  independent sub-queries.
- **No cross-session memory** — each question is a fresh run; you can't ask
  follow-ups that reference a prior analysis.
- **No human-in-the-loop checkpoint** — the plan executes without approval.
- **The `python_analysis` sandbox is not hardened** — it restricts builtins
  and bounds execution time, which is fine for a local demo, but is not safe
  for running untrusted code on a shared or internet-facing server. Use a
  container/gVisor sandbox for anything beyond personal use.
- **`web_search` (DuckDuckGo) is unreliable** — it is rate-limited and often
  returns empty. Switch to Tavily (the code path exists) for a demo you need
  to depend on.

## Possible next steps

- **Evaluation harness** — persist each run's trace to JSONL and chart task
  success rate, replan rate, tool-call validity, and per-node latency.
- **Trim critic calls** — only invoke the critic LLM on failed/empty results
  rather than every step, to cut token/quota usage roughly in half.
- **Human-in-the-loop** — let the user approve or edit the plan before
  execution.
- **Session memory** — persist state across questions for follow-ups.
