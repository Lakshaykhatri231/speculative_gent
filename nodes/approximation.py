"""
approximation_node — ISP approximation agent (qwen2.5:3b).
Predicts next k actions with exact city names to prevent typos.
Bootstrap logic ensures first round always starts with real searches.
"""
import re
import json
from state import AgentState
from llm_clients import approximation_llm, _count_tokens
from risk import order_by_risk
from config import K_STEPS


APPROX_PROMPT = """You are a travel planning agent.

Travel query: {query}
Origin city (spell EXACTLY as shown): {org}
Destination city (spell EXACTLY as shown): {dest}
Trip dates: {dates}



{done_warning}

{planner_warning}

Predict the next {k} tool actions. Use the EXACT city spellings above.

Available tools (ONLY these, no others):
{tools_str}

If you run out of unique tools before reaching {k} actions, write:
Action N: DONE
for the remaining lines. Do NOT repeat tools already completed.

Output exactly {k} lines in this format:
Action 1: ToolName[args]
Action 2: ToolName[args]"""


def _bootstrap_actions(org: str, dest: str, dates: list, k: int) -> list:
    """
    When trajectory is empty, return sensible first actions
    instead of relying on A to guess from nothing.
    Guarantees first round always does real searches.
    """
    date = dates[0] if dates else "2022-03-10"
    actions = [
        f"FlightSearch[{org}, {dest}, {date}]",
        f"AccommodationSearch[{dest}]",
        f"RestaurantSearch[{dest}]",
        f"AttractionSearch[{dest}]",
        f"GoogleDistanceMatrix[{org}, {dest}, self-driving]",
        f"FlightSearch[{dest}, {org}, {dates[-1] if len(dates) > 1 else date}]",
    ]
    return actions[:k]


def parse_k_actions(text: str, k: int, org: str = "", dest: str = "",
                    dates: list = None , already_done_tools_unique:set=None) -> list:
    """Extract k action strings from model output."""
    already_done_tools_unique = already_done_tools_unique or set()
    
    lines = text.strip().split("\n")
    actions = []
    pattern = re.compile(r"^Action\s*\d+\s*[:.)]\s*(.+)$", re.IGNORECASE)
    for line in lines:
        m = pattern.match(line.strip())
        if m:
            action = m.group(1).strip()

            # Stop collecting when model signals it is done
            if action.upper() == "DONE":
                break
            
            # Skip if tool type already done
            tool_name = action.split("[")[0].strip()
            if tool_name in already_done_tools_unique:
                continue
            if org:
                # replace any hyphenated version of org back to correct spelling
                action = re.sub(re.escape(org).replace(r'\ ', r'[-\s]'), org, action, flags=re.IGNORECASE)
            if dest:
                action = re.sub(re.escape(dest).replace(r'\ ', r'[-\s]'), dest, action, flags=re.IGNORECASE)

            actions.append(action)
            
        if len(actions) == k:
            break

    # If A returned garbage, use bootstrap actions
    if len(actions) == 0 and org and dest:
        actions = _bootstrap_actions(org, dest, dates or [], k)

    # No padding needed — DONE signal means A has no more unique tools to predict
    return actions[:k]


def approximation_node(state: AgentState) -> dict:
    scratchpad = state.get("scratchpad", "")

   

    # NEW — extract just the tool names that were already used
    already_done_tools = re.findall(r"Action \d+: (\w+)\[", scratchpad)
    already_done_tools_unique = list(dict.fromkeys(already_done_tools))

    print(f"[APPROX_DONE_TRACKING] full_scratchpad action lines found: {re.findall(r'Action \\d+: .+', scratchpad)}", flush=True)
    print(f"[APPROX_DONE_TRACKING] tools extracted for done_warning: {already_done_tools}", flush=True)


   
    # if len(scratchpad) > 800:
    #     scratchpad = "...\n" + scratchpad[-800:]

    try:
        notebook = json.loads(state.get("notebook_content", "{}"))
        nb_count = len(notebook.get("__entries__", []))
    except Exception:
        nb_count = 0

    step_n = state.get("step_n", 1)
    org    = state.get("org",  "")
    dest   = state.get("dest", "")
    dates  = state.get("date", [])

    # Bootstrap: first round with empty trajectory → use known good actions
    if step_n == 1 and not scratchpad.strip():
        speculated_steps = _bootstrap_actions(org, dest, dates, K_STEPS)
        risk_ordered_indices, _ = order_by_risk(
            speculated_steps, state.get("risk_profile", {})
        )

        print(f"[APPROX_RETURN] bootstrap path, rollback_flag=False", flush=True)
        print(f"[APPROX_RETURN] speculated_steps={speculated_steps}", flush=True)

        return {
            "speculated_steps":      speculated_steps,
            "risk_ordered_indices":  risk_ordered_indices,
            "executed_results":      [],
            "verified_mask":         [],
            "first_failure_idx":     -1,
            "rollback_flag":         False,
            "token_count_A":         state.get("token_count_A", 0),
            "date":                  dates,  # preserve — LangGraph resets lists
        }

    # Subsequent rounds: use LLM
    if nb_count < 6:
        planner_warning = f"⚠️ DO NOT call Planner yet — only {nb_count}/6 entries. Search more first."
    else:
        planner_warning = "✅ Enough data. You may call Planner[query] as the LAST action."


    if already_done_tools_unique:
        done_warning = (
            f"⛔ ALREADY COMPLETED TOOL TYPES — do NOT use these tools again:\n" +
            "\n".join(f"  - {t}" for t in already_done_tools_unique) +
            "\nPredict only tools NOT in the list above."
        )
    else:
        done_warning = ""    
    
    all_tools = [
        ("FlightSearch",          f"FlightSearch[Departure City, Destination City, YYYY-MM-DD]"),
        ("AccommodationSearch",   f"AccommodationSearch[City]"),
        ("RestaurantSearch",      f"RestaurantSearch[City]"),
        ("AttractionSearch",      f"AttractionSearch[City]"),
        ("GoogleDistanceMatrix",  f"GoogleDistanceMatrix[City, City, self-driving|taxi]"),
       
        ("Planner",               f"Planner[Full query]"),
    ]

    remaining_tools = [
        tool_str for tool_name, tool_str in all_tools
        if tool_name not in already_done_tools_unique
    ]

    tools_str  = "\n".join(remaining_tools)
    remaining_k = min(K_STEPS, len(remaining_tools))


    dates_str = ", ".join(dates[:2]) if dates else "2022-03-10"

    prompt = APPROX_PROMPT.format(
        query=state["query"][:300],
        org=org,
        dest=dest,
        dates=dates_str,
        step_n=step_n,
        notebook_count=nb_count,
       
        k=K_STEPS,
        planner_warning=planner_warning,
        done_warning=done_warning, 
        tools_str=tools_str,   
    )

    print(f"[APPROX_PROMPT] step_n={step_n}", flush=True)
    print(f"[APPROX_PROMPT] done_warning='{done_warning}'", flush=True)
   
    print(f"[APPROX_PROMPT] full_prompt={prompt}", flush=True)

    response = approximation_llm.invoke(prompt)
    tokens_A = _count_tokens(response)

    speculated_steps = parse_k_actions(
        response.content, K_STEPS,
        org=org, dest=dest, dates=dates,
        already_done_tools_unique=already_done_tools_unique, 
    )

    risk_ordered_indices, _ = order_by_risk(
        speculated_steps, state.get("risk_profile", {})
    )

    print(f"[APPROX_RETURN] LLM path, speculated_steps={speculated_steps}", flush=True)

    return {
        "speculated_steps":      speculated_steps,
        "risk_ordered_indices":  risk_ordered_indices,
        "executed_results":      [],
        "verified_mask":         [],
        "first_failure_idx":     -1,
        "rollback_flag":         False,
        "token_count_A":         state.get("token_count_A", 0) + tokens_A,
        "date":                  dates,  # preserve — LangGraph resets lists
    }