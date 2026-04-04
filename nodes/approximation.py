"""
approximation_node — ISP approximation agent (qwen2.5:3b).
Predicts next k actions with exact city names to prevent typos.

"""
import re
import json
from state import AgentState
from llm_clients import approximation_llm, _count_tokens
from risk import order_by_risk
from config import K_STEPS, MIN_CATEGORIES_FILLED


APPROX_PROMPT = """You are a travel planning agent.

Travel query: {query}

{planner_warning}

Predict the next {k} most useful actions to collect travel information.
Choose freely from the available tools below based on what information is still needed.

Available tools (ONLY these, no others):
{tools_str}

Output exactly {k} lines in this format:
Action 1: ToolName[args]
Action 2: ToolName[args]"""





def parse_k_actions(text: str, k: int, org: str = "", dest: str = "",
                    already_done_tools_unique:set=None) -> list:
    """Extract k action strings from model output."""
    already_done_tools_unique = already_done_tools_unique or set()
    
    lines = text.strip().split("\n")
    actions = []
    pattern = re.compile(r"^Action\s*\d+\s*[:.)]\s*(.+)$", re.IGNORECASE)
    for line in lines:
        m = pattern.match(line.strip())
        if m:
            action = m.group(1).strip()

            bracket_end = action.find(']')
            if bracket_end != -1:
                action = action[:bracket_end + 1]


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

   

    # No padding needed — DONE signal means A has no more unique tools to predict
    return actions[:k]


def approximation_node(state: AgentState) -> dict:
    scratchpad = state.get("scratchpad", "")

   

    # NEW — extract just the tool names that were already used
    already_done_tools = re.findall(r"Action \d+: (\w+)\[", scratchpad)
    already_done_tools_unique = set(already_done_tools)

    print(f"[APPROX_DONE_TRACKING] tools already done: {already_done_tools_unique}", flush=True)


   
    # if len(scratchpad) > 800:
    #     scratchpad = "...\n" + scratchpad[-800:]

    try:
        notebook = json.loads(state.get("notebook_content", "{}"))
        filled_categories = sum(1 for key in ("flights", "hotels", "restaurants", "attractions", "distances")
                                if len(notebook.get(key, [])) > 0)
    except Exception:
        filled_categories = 0

    step_n = state.get("step_n", 1)
    org    = state.get("org",  "")
    dest   = state.get("dest", "")
    dates  = state.get("date", [])

    

    # Subsequent rounds: use LLM
    if filled_categories < MIN_CATEGORIES_FILLED:
        planner_warning = f"⚠️ DO NOT call Planner yet — only {filled_categories}/{MIN_CATEGORIES_FILLED} categories filled. Search more first."
    else:
        planner_warning = "✅ Enough data. You may call Planner[query] as the LAST action."


    
    
    date_first = dates[0] if dates else "2022-03-10"

    all_tools = [
        ("FlightSearch",         f"FlightSearch[{org}, {dest}, {date_first}]"),
        ("AccommodationSearch",  f"AccommodationSearch[{dest}]"),
        ("RestaurantSearch",     f"RestaurantSearch[{dest}]"),
        ("AttractionSearch",     f"AttractionSearch[{dest}]"),
        ("GoogleDistanceMatrix", f"GoogleDistanceMatrix[{org}, {dest}, self-driving]"),
        ("Planner",              f"Planner[{state['query']}]"),
    ]

    remaining_tools = [
        tool_str for tool_name, tool_str in all_tools
        if tool_name not in already_done_tools_unique
    ]

    tools_str  = "\n".join(remaining_tools)
    remaining_k = min(K_STEPS, len(remaining_tools))


   
    prompt = APPROX_PROMPT.format(
        query=state["query"],
        k=remaining_k,
        planner_warning=planner_warning,
        tools_str=tools_str,
    )

    print(f"[APPROX_PROMPT] step_n={step_n}", flush=True)
   
   
    print(f"[APPROX_PROMPT] full_prompt={prompt}", flush=True)

    response = approximation_llm.invoke(prompt)
    tokens_A = _count_tokens(response)

    speculated_steps = parse_k_actions(
        response.content, remaining_k,
        org=org, dest=dest,
        already_done_tools_unique=already_done_tools_unique, 
    )

    # Pre-verification gate — drop premature Planner calls before they reach T
    if filled_categories < MIN_CATEGORIES_FILLED:
        filtered_steps = []
        for step in speculated_steps:
            tool_name = step.split("[")[0].strip()
            if tool_name == "Planner":
                print(f"[PLANNER_GATE] dropping premature Planner call — only {filled_categories}/{MIN_CATEGORIES_FILLED} categories filled", flush=True)
                continue
            filtered_steps.append(step)
        speculated_steps = filtered_steps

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