"""
state.py — Single TypedDict that flows through every LangGraph node.
All nodes READ from and WRITE to this state object.

LangGraph only persists keys that are declared here.
Any key returned by a node but absent from this TypedDict is silently
dropped — which was causing evaluator_node scores to disappear.
"""
from typing import TypedDict, List, Dict, Optional, Any


class AgentState(TypedDict):
    # ── Query info ────────────────────────────────────────────────────────────
    query:      str
    query_idx:  int
    ref_info:   str
    days:       int
    org:        str
    dest:       str
    visiting_city_number: int
    date:                 list
    people_number:        int
    local_constraint:     dict
    budget:               int
    level:                str

    # ── ReAct trajectory ──────────────────────────────────────────────────────
    scratchpad:       str
    step_n:           int
    notebook_content: str

    # ── Speculation ───────────────────────────────────────────────────────────
    k:                    int
    speculated_steps:     List[str]
    executed_results:     List[str]
    risk_ordered_indices: List[int]

    # ── Verification ──────────────────────────────────────────────────────────
    verified_mask:     List[bool]
    first_failure_idx: int
    rollback_flag:     bool

    # ── Rollback checkpoint ───────────────────────────────────────────────────
    checkpoint_scratchpad: str
    checkpoint_step_n:     int
    checkpoint_notebook:   str

    # ── Risk profile ──────────────────────────────────────────────────────────
    risk_profile: Dict[str, float]

    # ── Episode completion ────────────────────────────────────────────────────
    finished:        bool
    final_plan_text: str
    plan_structured: List[Dict]

    # ── Evaluation results (returned by evaluator_node) ───────────────────────
    # MUST be declared here or LangGraph silently drops them
    commonsense_score: float
    hard_score:        float
    final_pass:        bool

    # ── Per-episode metrics ───────────────────────────────────────────────────
    start_time:        float
    step_times:        List[float]
    token_count_A:     int
    token_count_T:     int
    rollback_count:    int
    speculation_hits:  int
    speculation_total: int
    cache_hits:        int
    cache_total:       int
    total_time:        float