"""
Node functions for the Research Analyst Agent graph.

Design notes:
- Planner produces a JSON plan up front (simpler + more demoable than a pure
  ReAct loop, and easier to show in the UI as a checklist).
- Critic runs after EVERY tool step and can either (a) let it proceed,
  (b) trigger a full replan if a step failed / returned nothing useful, or
  (c) mark the plan complete early if enough evidence has been gathered.
- This bounded-replan design (max_replans) is what prevents infinite loops
  while still giving you a genuine "self-correction" moment to demo.
"""

import json
import os
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from tools.sql_tool import sql_query, describe_table, get_schema_description
from tools.web_search_tool import web_search
from tools.rag_tool import internal_docs_search
from tools.python_analysis_tool import python_analysis

# Requires GOOGLE_API_KEY env var (get one free at https://aistudio.google.com/apikey)
# Using the "-latest" alias so this doesn't break again next time Google
# reshuffles model names -- it always points at Google's current default
# Flash model. Pin to an exact version (e.g. "gemini-3.5-flash") instead if
# you want reproducible behavior for a client-facing demo.
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
TOOLS = {
    "sql_query": sql_query,
    "describe_table": describe_table,
    "web_search": web_search,
    "internal_docs_search": internal_docs_search,
    "python_analysis": python_analysis,
}

# Lazily instantiated -- do NOT create ChatGoogleGenerativeAI at import time.
# If we did, importing this module (which happens as soon as app.py imports
# graph.build_graph) would crash before the user ever gets a chance to type
# their API key into the Streamlit sidebar. Instead we create it on first
# actual use, once GOOGLE_API_KEY is guaranteed to already be set.
_llm = None
_llm_model = None


def _get_llm():
    """Build (or rebuild) the client. Rebuilds when GEMINI_MODEL changes so
    switching models in the Streamlit sidebar takes effect without a restart."""
    global _llm, _llm_model
    model = os.environ.get("GEMINI_MODEL", MODEL_NAME)
    if _llm is None or _llm_model != model:
        _llm = ChatGoogleGenerativeAI(model=model, temperature=0.1)
        _llm_model = model
    return _llm


def _normalize_content(content) -> str:
    """
    Gemini (unlike Ollama) can return response.content as a list of content
    blocks (e.g. [{"type": "text", "text": "..."}]) instead of a plain
    string, depending on the response shape. Normalize either case to a
    single string before we try to regex/parse it.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return str(content)


def _extract_json(text) -> dict:
    """Gemini sometimes wraps JSON in markdown fences; strip those."""
    text = _normalize_content(text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"```json|```", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model output:\n{text}")
    return json.loads(match.group(0))


# ---------------------------------------------------------------------------
# PLANNER
# ---------------------------------------------------------------------------

PLANNER_SYSTEM_PROMPT = f"""You are the planning module of a research analyst agent.
Given a business question, produce a step-by-step plan using the available tools.

Available tools:
- sql_query: run read-only SQL against the business database.
  {get_schema_description()}
- describe_table: list the real column names and types of a table. Use this to
  recover when a sql_query step fails with "invalid identifier" -- never retry
  the same query with only cosmetic changes.
- internal_docs_search: search internal company notes/postmortems for relevant context.
- web_search: search the public web for external/industry context.
- python_analysis: run pandas/matplotlib code for calculations or charts beyond SQL
  (dataframes `sales`, `marketing_spend`, `customers` are pre-loaded).

Respond with ONLY a JSON object of this exact shape, no other text:
{{
  "plan": [
    {{"step_number": 1, "description": "...", "tool": "sql_query", "tool_input": "SELECT ..."}},
    {{"step_number": 2, "description": "...", "tool": "python_analysis", "tool_input": "..."}}
  ]
}}

Keep the plan to 3-5 steps. Prefer sql_query for data pulls, python_analysis for
calculations/comparisons, internal_docs_search to check if this was already
investigated internally, and web_search only for external context not in our data.
"""


def planner_node(state: dict) -> dict:
    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Business question: {state['question']}"),
    ]
    response = _get_llm().invoke(messages)
    parsed = _extract_json(response.content)

    plan = []
    for step in parsed["plan"]:
        plan.append({
            "step_number": step["step_number"],
            "description": step["description"],
            "tool": step["tool"],
            "tool_input": step.get("tool_input", ""),
            "status": "pending",
            "result": None,
        })

    return {
        "plan": plan,
        "current_step_index": 0,
        "trace": [{"node": "planner", "event": "plan_created", "plan": plan}],
    }


# ---------------------------------------------------------------------------
# TOOL EXECUTOR
# ---------------------------------------------------------------------------

def tool_executor_node(state: dict) -> dict:
    idx = state["current_step_index"]
    plan = state["plan"]
    step = plan[idx]

    tool_fn = TOOLS.get(step["tool"])
    if tool_fn is None:
        result = f"ERROR: unknown tool '{step['tool']}'"
        status = "failed"
    else:
        try:
            result = tool_fn.invoke(step["tool_input"])
            status = "failed" if str(result).startswith("ERROR") else "done"
        except Exception as e:
            result = f"ERROR invoking tool: {e}"
            status = "failed"

    updated_plan = [dict(s) for s in plan]
    updated_plan[idx]["status"] = status
    updated_plan[idx]["result"] = result

    return {
        "plan": updated_plan,
        "trace": [{
            "node": "tool_executor",
            "step_number": step["step_number"],
            "tool": step["tool"],
            "tool_input": step["tool_input"],
            "status": status,
            "result": result,
        }],
    }


# ---------------------------------------------------------------------------
# CRITIC
# ---------------------------------------------------------------------------

CRITIC_SYSTEM_PROMPT = """You are the critic module of a research analyst agent.
You just watched one plan step execute. Decide what happens next.

Respond with ONLY a JSON object of this exact shape, no other text:
{
  "decision": "continue" | "replan" | "complete",
  "reasoning": "one sentence explaining why"
}

- "continue": the step succeeded reasonably well, proceed to the next planned step.
- "replan": the step failed, returned an empty/unhelpful result, or revealed the
  original plan was based on a wrong assumption (e.g. wrong table/column names,
  a query that needs to be broadened). Only choose this if there's a genuinely
  better next step to try.
- "complete": we already have enough evidence across steps so far to answer the
  original question well; no need to run remaining steps.
"""


def critic_node(state: dict) -> dict:
    idx = state["current_step_index"]
    step = state["plan"][idx]

    context = f"""Original question: {state['question']}

Step just executed: {step['description']}
Tool: {step['tool']}
Status: {step['status']}
Result:
{step['result']}

Remaining planned steps: {[s['description'] for s in state['plan'][idx+1:]]}
"""
    messages = [
        SystemMessage(content=CRITIC_SYSTEM_PROMPT),
        HumanMessage(content=context),
    ]
    response = _get_llm().invoke(messages)
    parsed = _extract_json(response.content)

    return {
        "trace": [{
            "node": "critic",
            "decision": parsed["decision"],
            "reasoning": parsed["reasoning"],
        }],
    }


def route_after_critic(state: dict) -> str:
    """Conditional edge function -- reads the last critic decision from trace."""
    last_critic_event = next(
        (e for e in reversed(state["trace"]) if e["node"] == "critic"), None
    )
    decision = last_critic_event["decision"] if last_critic_event else "continue"

    if decision == "complete":
        return "synthesize"

    if decision == "replan":
        if state["replan_count"] >= state["max_replans"]:
            # guard against infinite replanning -- force synthesis with what we have
            return "synthesize"
        return "replan"

    # "continue"
    next_idx = state["current_step_index"] + 1
    if next_idx >= len(state["plan"]):
        return "synthesize"
    return "next_step"


def advance_step_node(state: dict) -> dict:
    return {"current_step_index": state["current_step_index"] + 1}


def replan_node(state: dict) -> dict:
    """Re-invokes the planner with full context of what's been tried so far,
    replacing remaining steps while keeping completed ones in the trace."""
    idx = state["current_step_index"]
    completed_summary = "\n".join(
        f"- Step {s['step_number']} ({s['tool']}): {s['status']} -> {str(s['result'])[:200]}"
        for s in state["plan"][: idx + 1]
    )

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"""Business question: {state['question']}

We already tried:
{completed_summary}

The last step didn't give us what we need. Produce a NEW plan for the
REMAINING work only (don't repeat steps that already succeeded). Number
new steps starting from {idx + 2}.

A retry must change what is actually being done -- a re-worded description or
a renamed alias on the same failing query is not a new plan. If a query failed
on an unknown table or column, the first new step must be describe_table."""),
    ]
    response = _get_llm().invoke(messages)
    parsed = _extract_json(response.content)

    new_steps = []
    for step in parsed["plan"]:
        new_steps.append({
            "step_number": step["step_number"],
            "description": step["description"],
            "tool": step["tool"],
            "tool_input": step.get("tool_input", ""),
            "status": "pending",
            "result": None,
        })

    updated_plan = state["plan"][: idx + 1] + new_steps

    return {
        "plan": updated_plan,
        "current_step_index": idx + 1,
        "replan_count": state["replan_count"] + 1,
        "trace": [{"node": "replanner", "event": "plan_revised", "new_steps": new_steps}],
    }


# ---------------------------------------------------------------------------
# SYNTHESIZER
# ---------------------------------------------------------------------------

SYNTHESIZER_SYSTEM_PROMPT = """You are the synthesis module of a research analyst agent.
Write a clear, executive-ready answer to the original business question using
only the evidence gathered across the plan steps. Structure it as:

## Key Finding
(1-2 sentences, the headline answer)

## Evidence
(bullet points citing which step/tool supported each claim)

## Recommendation
(1-3 concrete next actions)

Be direct and quantify things where the data allows. Do not invent numbers
that weren't in the tool results.
"""


def synthesizer_node(state: dict) -> dict:
    evidence = "\n\n".join(
        f"Step {s['step_number']} ({s['tool']}): {s['description']}\nResult: {s['result']}"
        for s in state["plan"]
        if s["status"] == "done"
    )

    messages = [
        SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
        HumanMessage(content=f"Original question: {state['question']}\n\nEvidence gathered:\n{evidence}"),
    ]
    response = _get_llm().invoke(messages)
    report = re.sub(r"<think>.*?</think>", "", _normalize_content(response.content), flags=re.DOTALL).strip()

    return {
        "final_report": report,
        "is_complete": True,
        "trace": [{"node": "synthesizer", "event": "report_generated"}],
    }