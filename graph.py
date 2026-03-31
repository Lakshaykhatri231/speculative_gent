"""
graph.py — Wires all nodes into the LangGraph StateGraph.

Graph is MOSTLY STATIC (fixed nodes and edges).
The only dynamic element is the conditional edge after commit_rollback_node
which routes back to approximation_node (loop) or forward to memory_update_node.
"""
from langgraph.graph import StateGraph, END

from state import AgentState
from nodes.memory_query       import memory_query_node
from nodes.approximation      import approximation_node
from nodes.speculation_executor import speculation_executor_node
from nodes.verification       import verification_node
from nodes.commit_rollback    import commit_rollback_node
from nodes.memory_update      import memory_update_node
from nodes.evaluator_node     import evaluator_node
from config import MAX_STEPS


# ── Conditional edge logic ────────────────────────────────────────────────────

def decide_next(state: AgentState) -> str:
    """
    After commit_rollback:
      → 'approximation' if the plan is not yet complete and steps remain
      → 'memory_update' if the plan is done (Planner called) or max steps hit
    """
    if state.get("finished", False):
        return "memory_update"
    if state.get("step_n", 0) > MAX_STEPS:
        return "memory_update"
    return "approximation"


# ── Build graph ───────────────────────────────────────────────────────────────

def build_graph():
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("memory_query",         memory_query_node)
    builder.add_node("approximation",         approximation_node)
    builder.add_node("speculation_executor",  speculation_executor_node)
    builder.add_node("verification",          verification_node)
    builder.add_node("commit_rollback",       commit_rollback_node)
    builder.add_node("memory_update",         memory_update_node)
    builder.add_node("evaluator",             evaluator_node)

    # Entry point
    builder.set_entry_point("memory_query")

    # Static edges
    builder.add_edge("memory_query",        "approximation")
    builder.add_edge("approximation",        "speculation_executor")
    builder.add_edge("speculation_executor", "verification")
    builder.add_edge("verification",         "commit_rollback")

    # Conditional edge: loop or finish
    builder.add_conditional_edges(
        "commit_rollback",
        decide_next,
        {
            "approximation": "approximation",
            "memory_update": "memory_update",
        },
    )

    # Final static edges
    builder.add_edge("memory_update", "evaluator")
    builder.add_edge("evaluator",     END)

    return builder.compile()
