"""
memory_update_node — Called once per episode after the plan is complete.
Computes per-tool rollback rates from this episode and writes them to
the memory store so the next episode has better risk estimates.
"""
import time
from state import AgentState
from memory_store import memory_store
from tools_wrapper import parse_action


def memory_update_node(state: AgentState) -> dict:
    """
    Derives per-tool speculation stats from this episode's trajectory and
    stores them in memory_store for future risk estimation.
    """
    steps   = state.get("speculated_steps",  [])
    mask    = state.get("verified_mask",     [])
    failure = state.get("first_failure_idx", -1)

    # Build per-tool stats: {tool: {rollbacks, total}}
    tool_stats: dict = {}
    for i, step in enumerate(steps):
        action_type, _ = parse_action(step)
        if not action_type:
            continue
        if action_type not in tool_stats:
            tool_stats[action_type] = {"rollbacks": 0, "total": 0}
        tool_stats[action_type]["total"] += 1
        # A step "rolled back" if it was the failure point
        if i == failure:
            tool_stats[action_type]["rollbacks"] += 1

    total_time = time.time() - state.get("start_time", time.time())

    episode_data = {
        "query_idx":       state.get("query_idx", -1),
        "tool_stats":      tool_stats,
        "total_time":      round(total_time, 2),
        "constraint_score": 0.0,        # filled in by evaluator_node
        "rollback_count":  state.get("rollback_count",   0),
        "speculation_hits": state.get("speculation_hits", 0),
        "speculation_total": state.get("speculation_total", 0),
        "cache_hits":      state.get("cache_hits",  0),
        "cache_total":     state.get("cache_total", 0),
    }

    memory_store.update(episode_data)

    return {}   # no state changes needed
