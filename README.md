# Research Analyst Agent

An autonomous agent that plans multi-step research tasks, calls tools
(SQL, internal RAG search, web search, Python analysis), self-corrects
via a critic loop, and synthesizes an executive-ready report — all
running locally on Ollama (qwen3:8b).

## Architecture

```
question
   |
planner  --(plan: list of steps)-->
   |
tool_executor <----------------.
   |                           |
critic --continue--> advance_step
   |
   |--replan--> replan --------'
   |
   `--complete--> synthesizer --> final_report
```

Run `python graph/build_graph.py` to print a Mermaid diagram of the exact
compiled graph (useful for docs/slides).

## Setup

```bash
# 1. Install Python deps
pip install -r requirements.txt --break-system-packages

# 2. Get a free Gemini API key (no credit card required)
#    -> https://aistudio.google.com/apikey
#    Then set it as an environment variable:

#    Windows (PowerShell):
#      $env:GOOGLE_API_KEY = "your-key-here"
#    Windows (permanent, restart terminal after):
#      setx GOOGLE_API_KEY "your-key-here"
#    macOS/Linux:
#      export GOOGLE_API_KEY="your-key-here"

# 3. Pull the embedding model in Ollama (still local -- free, no key needed)
ollama pull nomic-embed-text

# 4. Generate the sample business database
cd data && python generate_sample_data.py && cd ..

# 5. Build the internal-docs RAG index (a sample doc is already included
#    at data/internal_docs/q3_2025_campaign_notes.md)
python tools/rag_tool.py --build

# 6. Launch the UI
streamlit run ui/app.py
```

### Note on the LLM provider

The planner/critic/synthesizer nodes use **Gemini 2.5 Flash** via the free
Google AI Studio API (`langchain-google-genai`) rather than a local model.
This was switched from local Ollama (qwen3:8b) because small local models
struggle to reliably emit well-formed JSON for the planner/critic steps --
Gemini's free tier is dramatically more reliable for this without costing
anything, at modest rate limits (roughly 10-15 requests/minute, a few
hundred requests/day as of mid-2026 -- check
https://ai.google.dev/gemini-api/docs/rate-limits for current numbers,
since Google revises these periodically).

Embeddings for the RAG tool remain local (Ollama's `nomic-embed-text`) --
there's no reliability concern there, so no reason to send that over the
network or use up API quota.

To switch models, set `GEMINI_MODEL` env var (default: `gemini-2.5-flash`).

**Data privacy note:** Gemini's free tier may use inputs/outputs to improve
Google's models. Fine for this synthetic demo dataset -- if you later point
this at real company/client data, either enable billing (which changes the
data-use terms) or switch back to a local model for that phase.


## Demo script (the built-in "mystery")

The sample dataset deliberately encodes a discoverable story:

1. **Ask:** "Why did South region sales drop in Q3 2025?"
2. The agent should: query `sales` -> notice Widget Lite/South dropped in
   Jul-Sep 2025 -> query `marketing_spend` -> notice Search/Social spend
   was cut in South for that window -> check `internal_docs_search` ->
   find the internal note confirming this was a deliberate budget
   reallocation to the East region launch -> synthesize a report that ties
   cause (budget cut) to effect (sales drop) with a recommendation.
3. **Best demo moment:** if the first SQL query is too narrow (e.g. doesn't
   filter by product), the critic should catch an inconclusive result and
   trigger a replan — this is the "self-correction" moment worth pausing on
   live.

## Project structure

```
data/
  generate_sample_data.py     # builds business.duckdb (sales, marketing_spend, customers)
  internal_docs/              # markdown docs for the RAG tool
  business.duckdb             # generated, not committed
  faiss_internal_docs/        # generated FAISS index, not committed
tools/
  sql_tool.py                 # read-only SQL over DuckDB
  web_search_tool.py           # DuckDuckGo (swap to Tavily/SerpAPI easily)
  rag_tool.py                  # FAISS + Ollama embeddings over internal docs
  python_analysis_tool.py      # sandboxed pandas/matplotlib execution
graph/
  state.py                     # AgentState TypedDict (the whole trace lives here)
  nodes.py                     # planner / tool_executor / critic / replan / synthesizer
  build_graph.py                # wires nodes into the LangGraph state machine
ui/
  app.py                        # Streamlit UI with live trace panel
eval/
  (add your eval harness here -- see "Next steps")
```

## Build roadmap (1-2 week plan)

- **Days 1-2:** Get `sql_query` + a single-tool ReAct-style loop working
  reliably against qwen3:8b. This is usually the hardest part locally —
  validate the model can reliably emit the planner's JSON format before
  building anything else on top. If qwen3:8b struggles with structured
  JSON, try lowering temperature further or adding a repair step that
  re-prompts on parse failure.
- **Days 3-5:** Wire up the full LangGraph (planner -> executor -> critic ->
  synthesizer) with just the SQL tool. Get the happy path demoable.
- **Days 6-8:** Add `python_analysis` and `internal_docs_search` tools.
  Build the RAG index, write 2-3 more internal doc snippets so retrieval
  has real signal.
- **Days 9-10:** Add `web_search`, test the replan path deliberately
  (e.g. ask a question where the first SQL query is guaranteed to be too
  narrow) so you have a reliable "self-correction" moment for the demo.
- **Days 11-12:** Build the Streamlit trace UI, polish the report format.
- **Days 13-14:** Buffer for the eval harness (see below) and rehearsal.

## Next steps: evaluation

You already built an eval dashboard for the Exam Prep System — the same
pattern generalizes well here. Track per-run:
- **Task success rate** (did the final report actually answer the question —
  can be graded by a second LLM call as a judge)
- **Tool-call validity rate** (% of tool calls that didn't error out)
- **Replan rate** (how often the critic had to intervene)
- **Latency per node** (planner/tool/critic/synthesizer breakdown, useful
  since qwen3:8b is CPU-bound on your hardware)

A `trace` list is already accumulated in `AgentState` for every run — that's
your raw material; you just need to persist it (e.g. append to a JSONL file
per run) and build a small Streamlit page to chart it, mirroring your
existing eval dashboard.

## Safety note

`python_analysis_tool.py` executes model-generated code in-process with a
restricted builtins dict and a timeout. This is fine for a personal/local
demo. If you ever move this beyond your own machine (shared server,
client-facing), swap it for a Docker- or gVisor-isolated executor instead —
don't run model-generated code in-process on anything multi-tenant.
