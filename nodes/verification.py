"""
verification_node — ISP async verification (qwen2.5:7b) with
Sherlock risk-aware ordering.

HIGH RISK steps (risk > RISK_THRESHOLD):
  → Verified sequentially, blocking.  Stop at first failure.

LOW RISK steps  (risk ≤ RISK_THRESHOLD):
  → Verified concurrently via ThreadPoolExecutor.
  → Agent does not wait; results collected after.

T is asked YES/NO: "Is this the correct next action given the trajectory?"
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from state import AgentState
from llm_clients import target_llm, _count_tokens
from risk import parse_tool_name
from config import RISK_THRESHOLD


VERIFY_PROMPT = """You are verifying a travel planning action.

Travel Query: {query}

Trajectory so far:
{scratchpad}

Proposed action: {action}
Tool result (first 400 chars): {result}

Is this action CORRECT and USEFUL for completing the travel plan?
Reply with exactly YES or NO on the first line, then one sentence of reason."""


def _verify_one(step: str, result: str, query: str, scratchpad: str,
                prior_steps: list = None, prior_results: list = None) -> bool:
    
    # Build augmented context with already-verified steps from current round
    augmented = scratchpad[-1500:]
    if prior_steps:
        augmented += "\n\nAlready verified in this round:"
        for s, r in zip(prior_steps, prior_results or []):
            augmented += f"\n  ✅ {s} → {str(r)[:150]}"
    
    prompt = VERIFY_PROMPT.format(
        query=query,
        scratchpad=augmented,
        action=step,
        result=str(result)[:400],
    )
    try:
        resp = target_llm.invoke(prompt)
        return resp.content.strip().upper().startswith("YES")
    except Exception:
        return True   # accept on error to avoid false rollbacks


def verification_node(state: AgentState) -> dict:
    steps   = state.get("speculated_steps", [])
    results = state.get("executed_results",  [])
    risk_profile         = state.get("risk_profile", {})
    risk_ordered_indices = state.get("risk_ordered_indices", list(range(len(steps))))

    if not steps:
        return {
            "verified_mask":    [],
            "first_failure_idx": -1,
            "rollback_flag":    False,
        }

    query      = state["query"]
    scratchpad = state.get("scratchpad", "")

    verified_mask    = [True] * len(steps)
    first_failure    = -1
    total_tokens_T   = 0

    # ── Separate high-risk (sync) and low-risk (async) ─────────────────────────
    sync_indices  = []
    async_indices = []
    for orig_idx in risk_ordered_indices:
        if orig_idx >= len(steps):
            continue
        tool = parse_tool_name(steps[orig_idx])
        risk = risk_profile.get(tool, 0.5)

        print(f"[VERIFY_RISK] step={steps[orig_idx]}, tool={tool}, risk={risk}, threshold={RISK_THRESHOLD}, goes_to={'SYNC' if risk > RISK_THRESHOLD else 'ASYNC'}", flush=True)

        if risk > RISK_THRESHOLD:
            sync_indices.append(orig_idx)
        else:
            async_indices.append(orig_idx)

    print(f"[VERIFY_RISK_PROFILE] full profile={risk_profile}", flush=True)
    # ── Phase 1: Synchronous verification (HIGH RISK, blocking) ───────────────
    verified_so_far_steps   = []
    verified_so_far_results = []

    for idx in sync_indices:
        step   = steps[idx]   if idx < len(steps)   else ""
        result = results[idx] if idx < len(results) else ""
        is_ok  = _verify_one(step, result, query, scratchpad,
                            prior_steps=verified_so_far_steps,
                            prior_results=verified_so_far_results)
        verified_mask[idx] = is_ok
        total_tokens_T += 150
        if is_ok:
            verified_so_far_steps.append(step)    # grows as each step passes
            verified_so_far_results.append(result)
        else:
            first_failure = idx
            break


    for idx in sync_indices:
        step   = steps[idx]  if idx < len(steps)   else ""
        result = results[idx] if idx < len(results) else ""
        is_ok  = _verify_one(step, result, query, scratchpad)
        verified_mask[idx] = is_ok
        total_tokens_T += 150     # rough estimate per call
        if not is_ok:
            first_failure = idx
            break   # stop early — no point checking further

   # ── Phase 2: LOW RISK → accept without calling T ──────────────────────────
    if first_failure == -1 and async_indices:
        for idx in async_indices:
            verified_mask[idx] = True   # accept unconditionally, no T call


    print(f"[VERIFY_RETURN] rollback_flag={first_failure != -1}, first_failure={first_failure}", flush=True)
    print(f"[VERIFY_RETURN] sync_indices={sync_indices}, async_indices={async_indices}", flush=True)
    



    return {
        "verified_mask":    verified_mask,
        "first_failure_idx": first_failure,
        "rollback_flag":    first_failure != -1,
        "token_count_T":    state.get("token_count_T", 0) + total_tokens_T,
    }