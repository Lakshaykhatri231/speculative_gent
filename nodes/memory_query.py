"""
memory_query_node — First node in the graph.
Queries the memory store to get the current risk profile per tool.
On the very first episode all tools default to 0.5 (unknown).
After each completed episode memory_update_node writes new data
so the next episode's risk profile is more accurate.
"""
from state import AgentState
from memory_store import memory_store


def memory_query_node(state: AgentState) -> dict:
    risk_profile = memory_store.get_risk_profile()
    return {"risk_profile": risk_profile}
