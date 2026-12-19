"""
Streamlit UI for the Research Analyst Agent.

Run from project root:
  streamlit run ui/app.py

The trace panel on the left is the whole point of this demo -- it shows the
plan, each tool call, and any critic-triggered replanning as it happens live,
via LangGraph's .stream() rather than .invoke().
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from dotenv import find_dotenv, load_dotenv

# Load .env before reading GOOGLE_API_KEY below, so a key set there prefills
# the sidebar instead of the user having to paste it every run.
load_dotenv(find_dotenv())

st.set_page_config(page_title="Research Analyst Agent", layout="wide")
st.title("🔎 Research Analyst Agent")
st.caption("LangGraph + Gemini 2.5 Flash · SQL / RAG / Web / Python tools · local embeddings")

def clean_api_key(raw: str) -> tuple[str, str | None]:
    """
    Strip stray characters off a pasted API key.

    The key ends up in an HTTP header, which must be ASCII. Copying from a
    page with a "📋" copy button often drags the emoji along; because the
    field is a password input you can't see it, and the failure surfaces
    deep inside httpx as an unreadable UnicodeEncodeError. Catch it here.
    """
    key = raw.strip().strip("\"'")
    stripped = "".join(ch for ch in key if ch.isascii() and ch.isprintable())
    if stripped != key:
        removed = sorted({ch for ch in key if ch not in stripped})
        return stripped, (
            "Removed unexpected character(s) from the key: "
            + " ".join(f"{ch!r} (U+{ord(ch):04X})" for ch in removed)
            + ". Re-copy the key if this looks wrong."
        )
    return stripped, None


with st.sidebar:
    st.subheader("Gemini API key")
    api_key_input = st.text_input(
        "Paste your key",
        type="password",
        value=os.environ.get("GOOGLE_API_KEY", ""),
        help="Get a free key at https://aistudio.google.com/apikey",
    )
    if api_key_input:
        cleaned, warning = clean_api_key(api_key_input)
        if warning:
            st.warning(warning)
        if cleaned:
            os.environ["GOOGLE_API_KEY"] = cleaned
        else:
            st.error("That key contained no usable characters.")

    st.subheader("Model")
    # Free-tier daily request quotas differ a lot per model -- the newest
    # models get the smallest allowance. If you hit RESOURCE_EXHAUSTED, drop
    # to a lite model rather than waiting; the quota is per *day*.
    MODEL_CHOICES = [
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-3.5-flash",
    ]
    current_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")
    if current_model not in MODEL_CHOICES:
        MODEL_CHOICES.insert(0, current_model)
    chosen_model = st.selectbox(
        "Gemini model",
        MODEL_CHOICES,
        index=MODEL_CHOICES.index(current_model),
        help="Newer models have tighter free-tier daily quotas. "
             "Check https://ai.google.dev/gemini-api/docs/rate-limits",
    )
    os.environ["GEMINI_MODEL"] = chosen_model
    st.caption("~6 API calls per run (planner + one critic per step + synthesizer).")
    st.divider()

from graph.build_graph import build_graph, initial_state

EXAMPLE_QUESTIONS = [
    "Why did South region sales drop in Q3 2025?",
    "Which product category has the best marketing ROI by region?",
    "Which customer segment has the highest churn and why?",
]

with st.sidebar:
    st.subheader("Try an example")
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state["question_input"] = q
    st.divider()
    st.subheader("About")
    st.write(
        "This agent plans multi-step research tasks, calls SQL/RAG/Web/"
        "Python tools, self-corrects on failed steps, then synthesizes an "
        "executive-ready report -- using Gemini (free API) for "
        "reasoning and local embeddings for document search."
    )

question = st.text_input(
    "Ask a business question",
    key="question_input",
    placeholder="e.g. Why did South region sales drop in Q3 2025?",
)

run_clicked = st.button("Run analysis", type="primary")

col_trace, col_report = st.columns([1, 1])

if run_clicked and question.strip():
    app = build_graph()
    state = initial_state(question)

    with col_trace:
        st.subheader("Agent trace")
        trace_placeholder = st.container()
    with col_report:
        st.subheader("Report")
        report_placeholder = st.empty()
        report_placeholder.info("Report will appear here once synthesis completes.")

    rendered_steps = {}

    def stream_updates():
        """Wrap the graph stream so a quota error renders as a readable
        message instead of a 100-frame traceback."""
        try:
            yield from app.stream(state, config={"recursion_limit": 50})
        except Exception as e:
            text = str(e)
            if "RESOURCE_EXHAUSTED" in text or "429" in text:
                st.error(
                    f"**Gemini free-tier quota exhausted for `{chosen_model}`.**\n\n"
                    "This is a *per-day* limit, so retrying shortly will not help. "
                    "Pick a different model in the sidebar, or enable billing.\n\n"
                    "Usage: https://ai.dev/rate-limit"
                )
                st.stop()
            raise

    for update in stream_updates():
        for node_name, node_output in update.items():
            trace_events = node_output.get("trace", [])
            for event in trace_events:
                with trace_placeholder:
                    if event["node"] == "planner":
                        st.markdown("**📋 Plan created**")
                        for s in event["plan"]:
                            st.markdown(f"- Step {s['step_number']}: {s['description']} `({s['tool']})`")

                    elif event["node"] == "tool_executor":
                        icon = "✅" if event["status"] == "done" else "❌"
                        with st.expander(
                            f"{icon} Step {event['step_number']}: {event['tool']}",
                            expanded=(event["status"] != "done"),
                        ):
                            st.code(event["tool_input"], language="sql" if event["tool"] == "sql_query" else "text")
                            st.markdown("**Result:**")
                            st.text(str(event["result"])[:2000])

                    elif event["node"] == "critic":
                        emoji = {"continue": "➡️", "replan": "🔁", "complete": "🏁"}.get(event["decision"], "•")
                        st.markdown(f"{emoji} **Critic:** {event['decision']} — _{event['reasoning']}_")

                    elif event["node"] == "replanner":
                        st.markdown("**🔁 Plan revised**")
                        for s in event["new_steps"]:
                            st.markdown(f"- Step {s['step_number']}: {s['description']} `({s['tool']})`")

                    elif event["node"] == "synthesizer":
                        st.markdown("**🏁 Synthesizing final report...**")

            if node_output.get("final_report"):
                with col_report:
                    report_placeholder.markdown(node_output["final_report"])

elif run_clicked:
    st.warning("Enter a question first.")
