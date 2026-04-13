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


APPROX_PROMPT = """You are a travel planning agent. Your job is to predict the next most useful tool actions to collect travel information.

IMPORTANT RULES:
- Only call tools from the Available tools list
- Fill in the correct origin, destination, and date from the Trip details
- Do not add extra arguments, dates, or parameters inside brackets
- Output exactly {k} actions, no more, no less

CORRECT FORMAT EXAMPLES:
example 1: FlightSearch[OriginCity, DestCity, YYYY-MM-DD]
example 2: AccommodationSearch[DestCity]
example 3: RestaurantSearch[DestCity]
example 4: AttractionSearch[DestCity]
example 5: GoogleDistanceMatrix[OriginCity, DestCity, self-driving]
example 6: Planner[full natural language travel query goes here]

these are only examples that shows correct format and arguments for various action calls.

Now complete the real task:
Travel query: {query}
Trip details: from {org} to {dest}, date {date_first}

{planner_warning}

Available tools:
{tools_str}

Predict the next {k} most useful actions from the "Available tools" list only:
Action 1: ToolName[args]
Action 2: ToolName[args]
....


"""





def parse_k_actions(text: str, k: int, org: str = "", dest: str = "",
                    already_done_tools_unique:set=None, query: str = "") -> list:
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

            # Handle empty brackets
            if action.endswith('[]'):
                tool_name = action.split('[')[0].strip()
                if tool_name == "Planner":
                     action = f"Planner[{query[:50]}]"
                else:
                    # empty brackets on data tools means broken prediction — drop it
                    continue    


            
            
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
    ("FlightSearch",         "FlightSearch[origin, destination, date]"),
    ("AccommodationSearch",  "AccommodationSearch[city]"),
    ("RestaurantSearch",     "RestaurantSearch[city]"),
    ("AttractionSearch",     "AttractionSearch[city]"),
    ("GoogleDistanceMatrix", "GoogleDistanceMatrix[origin, destination, self-driving]"),
    ("Planner",              "Planner[your travel query]"),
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
        org=org,
        dest=dest,
        date_first=date_first,
    )

    print(f"[APPROX_PROMPT] step_n={step_n}", flush=True)
   
   
    print(f"[APPROX_PROMPT] full_prompt={prompt}", flush=True)

    response = approximation_llm.invoke(prompt)
    tokens_A = _count_tokens(response)

    speculated_steps = parse_k_actions(
        response.content, remaining_k,
        org=org, dest=dest,
        already_done_tools_unique=already_done_tools_unique, 
        query=state["query"],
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