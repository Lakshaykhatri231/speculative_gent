"""
baseline/sequential_react.py — Sequential ReAct baseline.
T (qwen2.5:7b) makes ALL decisions with full context.
Explicitly tracks what's collected vs missing to prevent repeated calls.
"""
import time
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from llm_clients import target_llm, _count_tokens
from tools_wrapper import (
    execute_tool, parse_action,
    generate_final_plan, parse_plan_to_days,
    set_query_context
)
from config import MAX_STEPS

# All tools T must use before calling Planner
REQUIRED_TOOLS = [
    ("FlightSearch",        lambda org, dest, dates: f"FlightSearch[{org}, {dest}, {dates[0]}]"),
    ("AccommodationSearch", lambda org, dest, dates: f"AccommodationSearch[{dest}]"),
    ("RestaurantSearch",    lambda org, dest, dates: f"RestaurantSearch[{dest}]"),
    ("AttractionSearch",    lambda org, dest, dates: f"AttractionSearch[{dest}]"),
    ("GoogleDistanceMatrix",lambda org, dest, dates: f"GoogleDistanceMatrix[{org}, {dest}, self-driving]"),
    ("ReturnFlight",        lambda org, dest, dates: f"FlightSearch[{dest}, {org}, {dates[-1]}]"),
]

REACT_PROMPT = """You are an expert travel planning agent. Your task is to collect all necessary information to create a comprehensive travel plan, then generate the plan.

Travel Query: {query}

You must collect information using the available tools before creating a plan. Each tool call returns real data from the travel database that you MUST use in your final plan.

Available Tools:
- FlightSearch[Departure City, Destination City, YYYY-MM-DD]: Search for available flights between cities on a specific date. Returns real flight numbers, prices, and times.
- AccommodationSearch[City]: Search for available hotels and accommodations in a city. Returns real hotel names, prices, and room types.
- RestaurantSearch[City]: Search for restaurants in a city. Returns real restaurant names and cuisine types.
- AttractionSearch[City]: Search for tourist attractions in a city. Returns real attraction names.
- GoogleDistanceMatrix[Origin, Destination, self-driving|taxi]: Get driving distance and cost between cities.
- Planner[Full original query]: Generate the final travel plan using all collected information. Call this ONLY after all searches are complete.

Information Collected So Far:
{collected}

Information Still Needed (complete these before calling Planner):
{missing}

Recent Search Results:
{scratchpad}

Instructions:
1. Look at "Information Still Needed" above
2. Pick the FIRST item from that list
3. Output that exact tool call on one line
4. When "Information Still Needed" is empty, call Planner[{short_query}]

Output exactly one tool call on one line, nothing else:"""


def run_sequential_react(query: str, query_data: dict, query_idx: int = 0) -> dict:
    set_query_context(query_idx)

    org    = query_data.get("org", "")
    dest   = query_data.get("dest", "")
    days   = int(query_data.get("days", 3))
    budget = int(query_data.get("budget", 999999))
    dates  = query_data.get("date", [])
    if not dates:
        dates = ["2022-03-10", "2022-03-12"]

    scratchpad      = ""
    step_n          = 1
    notebook        = {}
    finished        = False
    final_plan_text = ""
    plan_structured = []
    tokens_total    = 0
    step_times      = []
    start_time      = time.time()
    done_tools      = set()  # tracks which tool types have been called

    while step_n <= MAX_STEPS and not finished:

        # Build collected/missing lists
        collected_lines = [f"  ✓ {t}" for t in done_tools] or ["  (nothing yet)"]
        missing_lines   = [
            f"  → {t[1](org, dest, dates)}"
            for t in REQUIRED_TOOLS
            if t[0] not in done_tools
        ]

        # All required tools done → generate plan
        if not missing_lines:
            final_plan_text = generate_final_plan(
                notebook, query, target_llm,
                days=days, org=org, dest=dest, budget=budget
            )
            plan_structured = parse_plan_to_days(final_plan_text, days)
            finished = True
            break

        scr_short = scratchpad[-1500:] if len(scratchpad) > 1500 else scratchpad

        prompt = REACT_PROMPT.format(
            query=query,
            collected="\n".join(collected_lines),
            missing="\n".join(missing_lines),
            scratchpad=scr_short if scr_short else "(no searches done yet)",
            short_query=query[:100],
        )

        try:
            resp         = target_llm.invoke(prompt)
            raw          = resp.content.strip()
            tokens_total += _count_tokens(resp)
        except Exception:
            break

        # Extract action — take first line that looks like a tool call
        action = ""
        for line in raw.split("\n"):
            line = line.strip()
            if "[" in line and "]" in line:
                # Remove any "Action:" prefix
                if ":" in line:
                    line = line.split(":", 1)[-1].strip()
                action = line
                break

        if not action:
            # Force the next missing tool
            action = missing_lines[0].strip("  → ")

        action_type, action_arg = parse_action(action)
        print(f"[baseline] step={step_n}, done={len(done_tools)}/6 {done_tools}, action={action[:70]}", flush=True)

        if action_type is None:
            # Force next missing tool
            action = missing_lines[0].strip("  → ")
            action_type, action_arg = parse_action(action)
            if action_type is None:
                step_n += 1
                continue

        if action_type == "Planner":
            final_plan_text = generate_final_plan(
                notebook, query, target_llm,
                days=days, org=org, dest=dest, budget=budget
            )
            plan_structured = parse_plan_to_days(final_plan_text, days)
            finished = True
            step_times.append(time.time() - start_time)
            step_n += 1
            break
        elif action_type == "NotebookWrite":
            entries = notebook.get("__entries__", [])
            entries.append({"desc": action_arg or "", "data": notebook.get("_last_result", "")})
            notebook["__entries__"] = entries
            observation = f"Written: {action_arg}"
        else:
            observation = execute_tool(action, notebook)
            notebook["_last_result"] = observation
            entries = notebook.get("__entries__", [])
            entries.append({
                "desc": f"{action_type}[{action_arg}]",
                "data": str(observation)[:500]
            })
            notebook["__entries__"] = entries
            # Mark this tool type as done
            if action_type == "FlightSearch":
                parts = [p.strip().lower() for p in (action_arg or "").split(",")]
                # Return flight: dest is departure city (first arg)
                print(f"[baseline] FlightSearch parts[0]={parts[0] if parts else '?'}, dest={dest.lower()}, match={parts and dest.lower() in parts[0]}", flush=True)
                if parts and dest.lower() in parts[0]:
                    done_tools.add("ReturnFlight")
                else:
                    done_tools.add("FlightSearch")
            else:
                done_tools.add(action_type)

        scratchpad += (
            f"\nAction {step_n}: {action}\n"
            f"Observation {step_n}: {str(observation)[:300]}\n"
        )
        step_times.append(time.time() - start_time)
        step_n += 1

    if not finished:
        final_plan_text = generate_final_plan(
            notebook, query, target_llm,
            days=days, org=org, dest=dest, budget=budget
        )
        plan_structured = parse_plan_to_days(final_plan_text, days)

    total_time = time.time() - start_time

    return {
        "query":           query,
        "plan":            plan_structured,
        "final_plan_text": final_plan_text,
        "total_time":      round(total_time, 2),
        "avg_step_time":   round(total_time / max(len(step_times), 1), 2),
        "total_tokens":    tokens_total,
        "steps_taken":     step_n - 1,
    }