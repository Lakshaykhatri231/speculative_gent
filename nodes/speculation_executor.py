"""
speculation_executor_node — Executes the k=6 speculated tool calls.

Before each execution checks:
  1. episode_cache   (Way 1 — Speculative Actions: within-task cache)
  2. persistent_cache (Way 3 — our novel extension: cross-task cache)
Only on a cache miss does it actually call the TravelPlanner tool.
Results are stored in both caches after execution.
"""
import json
from state import AgentState
from cache import episode_cache, persistent_cache
from tools_wrapper import execute_tool, parse_action


def speculation_executor_node(state: AgentState) -> dict:
    speculated_steps = state.get("speculated_steps", [])
    notebook_raw     = state.get("notebook_content", "{}")

    try:
        notebook = json.loads(notebook_raw) if notebook_raw else {}
    except Exception:
        notebook = {}

    executed_results = []
    cache_hits  = state.get("cache_hits",  0)
    cache_total = state.get("cache_total", 0)

    for step in speculated_steps:
        action_type, action_arg = parse_action(step)

        if action_type is None:
            executed_results.append("Invalid action format.")
            continue

        args_key = action_arg.strip() if action_arg else ""

        # ── Cache lookup: episode first, then persistent ──────────────────────
        cache_total += 1
        result = episode_cache.get(action_type, args_key)
        if result is not None:
            cache_hits += 1
            executed_results.append(result)
            notebook["_last_result"] = result
            continue

        result = persistent_cache.get(action_type, args_key)
        if result is not None:
            cache_hits += 1
            # Warm up episode cache from persistent
            episode_cache.set(action_type, args_key, result)
            executed_results.append(result)
            notebook["_last_result"] = result
            continue

        # ── Cache miss → execute tool ─────────────────────────────────────────
        result = execute_tool(step, notebook)
        notebook["_last_result"] = result

        # Store in both caches (except Planner — result is never reusable)
        if action_type != "Planner":
            episode_cache.set(action_type, args_key, result)
            persistent_cache.set(action_type, args_key, result)

        executed_results.append(result)

    return {
        "executed_results": executed_results,
        "notebook_content": json.dumps(notebook),
        "cache_hits":  cache_hits,
        "cache_total": cache_total,
    }
