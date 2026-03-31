"""
risk.py — Sherlock-inspired risk-aware step ordering.

High-risk steps (risk > RISK_THRESHOLD) are moved to the front and verified
synchronously (blocking). Low-risk steps are moved to the back and verified
asynchronously (concurrent threads). This gives Sherlock's latency benefit
without its accuracy sacrifice.
"""
import re
from typing import List, Dict, Tuple
from config import RISK_THRESHOLD


def parse_tool_name(action: str) -> str:
    """Extract 'FlightSearch' from 'FlightSearch[NYC, London, 2022-03-10]'."""
    match = re.match(r"^(\w+)\[", action.strip())
    return match.group(1) if match else "Unknown"


def order_by_risk(
    speculated_steps: List[str],
    risk_profile: Dict[str, float],
    threshold: float = RISK_THRESHOLD,
) -> Tuple[List[int], List[bool]]:
    """
    Sherlock-inspired risk-aware ordering.

    Returns:
        risk_ordered_indices : original step indices sorted high-risk first.
        is_sync              : per-slot bool — True means synchronous verification.

    Usage in verification_node:
        for i, orig_idx in enumerate(risk_ordered_indices):
            if is_sync[i]:   # HIGH RISK → block and wait
                verify_synchronously(...)
            else:            # LOW RISK  → run concurrently
                verify_async(...)
    """
    step_risks: List[Tuple[int, float]] = []
    for i, step in enumerate(speculated_steps):
        tool  = parse_tool_name(step)
        risk  = risk_profile.get(tool, 0.5)
        step_risks.append((i, risk))

    # Descending: highest risk first
    step_risks.sort(key=lambda x: x[1], reverse=True)

    risk_ordered_indices = [idx  for idx, _    in step_risks]
    is_sync              = [risk > threshold for _, risk in step_risks]

    return risk_ordered_indices, is_sync
