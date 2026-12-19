"""
Wires the planner -> tool_executor -> critic -> (continue/replan/complete)
state machine together using LangGraph.

This is the piece worth showing in a demo/architecture diagram directly --
`app.get_graph().draw_mermaid()` (see bottom) gives you a Mermaid diagram
you can drop straight into docs or a slide.
"""

from langgraph.graph import StateGraph, END
from graph.state import AgentState
from graph.nodes import (
    planner_node,
    tool_executor_node,
    critic_node,
    route_after_critic,
    advance_step_node,
    replan_node,
    synthesizer_node,
)


def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("tool_executor", tool_executor_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("advance_step", advance_step_node)
    workflow.add_node("replan", replan_node)
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "tool_executor")
    workflow.add_edge("tool_executor", "critic")

    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "next_step": "advance_step",
            "replan": "replan",
            "synthesize": "synthesizer",
        },
    )

    workflow.add_edge("advance_step", "tool_executor")
    workflow.add_edge("replan", "tool_executor")
    workflow.add_edge("synthesizer", END)

    return workflow.compile()


def initial_state(question: str) -> dict:
    return {
        "question": question,
        "plan": [],
        "current_step_index": 0,
        "trace": [],
        "replan_count": 0,
        "max_replans": 2,
        "final_report": None,
        "is_complete": False,
    }


if __name__ == "__main__":
    app = build_graph()
    print(app.get_graph().draw_mermaid())
