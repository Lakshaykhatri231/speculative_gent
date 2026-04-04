"""
commit_rollback_node — Commits verified steps or runs T on rollback.

KEY FIX: passes org, dest, budget, days to generate_final_plan so the
transport rule and budget filtering in tools_wrapper work correctly.
"""
import json
import time
from state import AgentState
from tools_wrapper import (execute_tool, parse_action, generate_final_plan,
                           parse_plan_to_days, set_query_context,
                           _parse_tool_result_to_entries)
from llm_clients import target_llm, _count_tokens
from config import MAX_STEPS, MIN_CATEGORIES_FILLED



CORRECT_STEP_PROMPT = """You are a travel planning agent collecting information.

Travel query: {query}

Steps taken so far:
{scratchpad}

Notebook entries collected: {notebook_count} / {min_needed} needed.
{planner_warning}

Tools: FlightSearch[City, City, YYYY-MM-DD] | AccommodationSearch[City] |
RestaurantSearch[City] | AttractionSearch[City] | CitySearch[State] |
GoogleDistanceMatrix[City, City, self-driving|taxi] |
NotebookWrite[desc] | Planner[query]

⚠️ IMPORTANT: The following action was predicted but needs to be executed now:
{failed_step}

Reply with EXACTLY this action on the first line and nothing else:
{failed_step}"""


def _should_allow_planner(notebook: dict, days: int, step_n: int) -> bool:
    filled_categories = sum(1 for key in ("flights", "hotels", "restaurants", "attractions", "distances")
                            if len(notebook.get(key, [])) > 0)
    return filled_categories >= MIN_CATEGORIES_FILLED or step_n >= MAX_STEPS - 3


def _get_fallback_action(notebook: dict, query: str, days: int,
                         org: str, dest: str) -> str:
    has_flight     = len(notebook.get("flights",     [])) > 0
    has_hotel      = len(notebook.get("hotels",      [])) > 0
    has_restaurant = len(notebook.get("restaurants", [])) > 0
    has_attraction = len(notebook.get("attractions", [])) > 0

    if not has_flight and org and dest:
        return f"FlightSearch[{org}, {dest}, 2022-03-10]"
    elif not has_hotel and dest:
        return f"AccommodationSearch[{dest}]"
    elif not has_restaurant and dest:
        return f"RestaurantSearch[{dest}]"
    elif not has_attraction and dest:
        return f"AttractionSearch[{dest}]"
    else:
        return f"NotebookWrite[Summary of collected travel information]"


def _commit_step(step, result, notebook, scratchpad, step_n, step_times,
                 start_time, hits, total):
    print(f"[COMMIT_STEP] committing: {step}", flush=True)
    action_type, action_arg = parse_action(step)
    if not action_type:
        return scratchpad, step_n, step_times, hits, total

    scratchpad += (
        f"\nThought {step_n}: I will use {action_type}.\n"
        f"Action {step_n}: {step}\n"
        f"Observation {step_n}: {str(result)[:500]}"
    )
    step_times.append(time.time() - start_time)
    step_n += 1
    hits   += 1
    total  += 1

    if action_type == "NotebookWrite":
        entries = notebook.get("__entries__", [])
        entries.append({
            "desc": action_arg or "",
            "data": notebook.get("_last_result", result)
        })
        notebook["__entries__"] = entries
    else:
        notebook["_last_result"] = result

    return scratchpad, step_n, step_times, hits, total


def commit_rollback_node(state: AgentState) -> dict:
    steps       = state.get("speculated_steps",  [])
    results     = state.get("executed_results",  [])
    failure_idx = state.get("first_failure_idx", -1)
    rollback    = state.get("rollback_flag",     False)

    scratchpad = state.get("scratchpad", "")
    step_n     = state.get("step_n", 1)
    start_time = state.get("start_time", time.time())
    org        = state.get("org",  "")
    dest       = state.get("dest", "")
    days       = int(state.get("days", 3))
    budget     = int(state.get("budget", 999999))   # ← NEW: read budget from state

    try:
        notebook = json.loads(state.get("notebook_content", "{}"))
    except Exception:
        notebook = {}

    for key in ("flights", "hotels", "restaurants", "attractions", "distances"):
        notebook.setdefault(key, [])

    flights_count     = len(notebook.get("flights",     []))
    hotels_count      = len(notebook.get("hotels",      []))
    restaurants_count = len(notebook.get("restaurants", []))
    attractions_count = len(notebook.get("attractions", []))
    distances_count   = len(notebook.get("distances",   []))
    print(f"[CR_ENTER] step_n={step_n}, days={days}, rollback={rollback}", flush=True)
    print(f"[CR_ENTER] notebook categories: flights={flights_count}, hotels={hotels_count}, restaurants={restaurants_count}, attractions={attractions_count}, distances={distances_count}", flush=True)
    print(f"[CR_ENTER] rollback={rollback}, type={type(rollback)}", flush=True)

    hits           = state.get("speculation_hits",  0)
    total          = state.get("speculation_total", 0)
    rollback_count = state.get("rollback_count",    0)
    step_times     = list(state.get("step_times",   []))
    finished       = False
    final_plan_text = state.get("final_plan_text",  "")
    plan_structured = state.get("plan_structured",  [])
    tokens_T        = state.get("token_count_T",    0)

    commit_until = failure_idx if (rollback and failure_idx >= 0) else len(steps)

    # ── Commit verified steps ─────────────────────────────────────────────────
    for i in range(commit_until):
        step   = steps[i]   if i < len(steps)   else ""
        result = results[i] if i < len(results) else ""
        if not step:
            continue

        action_type, action_arg = parse_action(step)
        if not action_type:
            continue

        # ── PLANNER GATE ──────────────────────────────────────────────────────
        if action_type == "Planner" or result == "PLANNER_CALLED":
            if not _should_allow_planner(notebook, days, step_n):
                nb_count   = len(notebook.get("__entries__", []))
                min_needed = MIN_NOTEBOOK_ENTRIES
                fallback   = _get_fallback_action(notebook, state["query"],
                                                  days, org, dest)
                fallback_result = execute_tool(fallback, notebook)
                scratchpad += (
                    f"\nThought {step_n}: Need more data first "
                    f"({nb_count}/{min_needed} entries). Using "
                    f"{parse_action(fallback)[0]}.\n"
                    f"Action {step_n}: {fallback}\n"
                    f"Observation {step_n}: {str(fallback_result)[:500]}"
                )
                step_times.append(time.time() - start_time)
                step_n += 1
                total  += 1
                notebook["_last_result"] = fallback_result
                fallback_type, fallback_arg = parse_action(fallback)
                if fallback_type not in ("NotebookWrite", "Planner") and fallback_result:
                    new_entries = _parse_tool_result_to_entries(fallback_type, fallback_arg, fallback_result)
                    category_map = {
                        "flight":     "flights",
                        "hotel":      "hotels",
                        "restaurant": "restaurants",
                        "attraction": "attractions",
                        "distance":   "distances",
                    }
                    for entry in new_entries:
                        cat = entry.get("category", "")
                        notebook_key = category_map.get(cat)
                        if notebook_key:
                            notebook[notebook_key].append(entry)
                    print(f"[AUTO_COMMIT_FALLBACK] {fallback_type} produced {len(new_entries)} structured entries", flush=True)
                continue

            # Enough data — generate plan
            set_query_context(state.get("query_idx", -1))
            # ← KEY FIX: pass org, dest, budget so transport rule is correct
            final_plan_text = generate_final_plan(
                notebook, state["query"], target_llm,
                days=days, org=org, dest=dest, budget=budget
            )
            plan_structured = parse_plan_to_days(final_plan_text, days)
            scratchpad += (
                f"\nThought {step_n}: All information collected. Generating plan.\n"
                f"Action {step_n}: {step}\n"
                f"Observation {step_n}: Plan generated ({len(plan_structured)} days)."
            )
            step_n  += 1
            finished = True
            break

        # Normal step
        scratchpad, step_n, step_times, hits, total = _commit_step(
            step, result, notebook, scratchpad, step_n, step_times,
            start_time, hits, total
        )
        # Auto-write every tool result to notebook as structured entries
        if action_type not in ("NotebookWrite", "Planner") and result:
            new_entries = _parse_tool_result_to_entries(action_type, action_arg, result)
            category_map = {
                "flight":     "flights",
                "hotel":      "hotels",
                "restaurant": "restaurants",
                "attraction": "attractions",
                "distance":   "distances",
            }
            for entry in new_entries:
                cat = entry.get("category", "")
                notebook_key = category_map.get(cat)
                if notebook_key:
                    notebook[notebook_key].append(entry)
            print(f"[AUTO_COMMIT] {action_type} produced {len(new_entries)} structured entries", flush=True)


    filled_categories = sum(1 for key in ("flights", "hotels", "restaurants", "attractions", "distances")
                            if len(notebook.get(key, [])) > 0)
    print(f"[CR_AFTER_LOOP] step_n={step_n}, filled_categories={filled_categories}/5, finished={finished}", flush=True)
    print(f"[CR_PROACTIVE] filled_categories={filled_categories}, min_needed={MIN_CATEGORIES_FILLED}, days={days}, allow={_should_allow_planner(notebook, days, step_n)}", flush=True)

    # ── PROACTIVE PLAN TRIGGER ────────────────────────────────────────────────
    if not finished and not rollback:
        if _should_allow_planner(notebook, days, step_n):
            set_query_context(state.get("query_idx", -1))
            final_plan_text = generate_final_plan(
                notebook, state["query"], target_llm,
                days=days, org=org, dest=dest, budget=budget
            )
            plan_structured = parse_plan_to_days(final_plan_text, days)
            scratchpad += (
                f"\nThought {step_n}: Notebook full — generating plan proactively.\n"
                f"Action {step_n}: Planner[{state['query'][:80]}]\n"
                f"Observation {step_n}: Plan generated ({len(plan_structured)} days)."
            )
            step_n  += 1
            finished = True


    # ── ROLLBACK: T generates one correct step ────────────────────────────────
    if rollback and not finished:
        rollback_count += 1
        total += 1

        failed_step = steps[failure_idx] if failure_idx >= 0 and failure_idx < len(steps) else ""
    
        print(f"[ROLLBACK] forcing T to execute failed step: {failed_step}", flush=True)

        filled_categories = sum(1 for key in ("flights", "hotels", "restaurants", "attractions", "distances")
                                if len(notebook.get(key, [])) > 0)
        min_needed = MIN_CATEGORIES_FILLED
        pw = (f"⚠️ DO NOT call Planner yet — collect more information first "
              f"({filled_categories}/{min_needed} categories filled)."
              if filled_categories < min_needed
              else "✅ You may call Planner now.")

        prompt = CORRECT_STEP_PROMPT.format(
            query=state["query"][:300],
            scratchpad=scratchpad[-800:],
            notebook_count=filled_categories,
            min_needed=min_needed,
            planner_warning=pw,
            failed_step=failed_step, 
        )


        print(f"[T_CORRECTION_PROMPT] full prompt sent to T:", flush=True)
        print(f"{prompt}", flush=True)
        print(f"[T_CORRECTION_PROMPT] scratchpad tail T sees (last 800 chars as it gets this part of scratchpad):", flush=True)
        print(f"'{scratchpad[-800:]}'", flush=True)
        print(f"[T_CORRECTION_PROMPT] notebook categories filled: flights={len(notebook.get('flights',[]))}, hotels={len(notebook.get('hotels',[]))}, restaurants={len(notebook.get('restaurants',[]))}, attractions={len(notebook.get('attractions',[]))}, distances={len(notebook.get('distances',[]))}", flush=True)

        try:
            resp = target_llm.invoke(prompt)
            tokens_T += _count_tokens(resp)
            correct_action = resp.content.strip().split("\n")[0].strip()

            print(f"[ROLLBACK_CORRECTION] A's failed step was: {steps[failure_idx] if failure_idx < len(steps) else 'unknown'}", flush=True)
            print(f"[ROLLBACK_CORRECTION] T's corrected step is: {correct_action}", flush=True)


            action_type, action_arg = parse_action(correct_action)

            if action_type:
                if action_type == "Planner" and not _should_allow_planner(
                        notebook, days, step_n):
                    correct_action = _get_fallback_action(
                        notebook, state["query"], days, org, dest)
                    action_type, action_arg = parse_action(correct_action)

                correct_result = execute_tool(correct_action, notebook)

                if action_type not in ("NotebookWrite", "Planner") and correct_result:
                    new_entries = _parse_tool_result_to_entries(action_type, action_arg, correct_result)
                    category_map = {
                        "flight":     "flights",
                        "hotel":      "hotels",
                        "restaurant": "restaurants",
                        "attraction": "attractions",
                        "distance":   "distances",
                    }
                    for entry in new_entries:
                        cat = entry.get("category", "")
                        notebook_key = category_map.get(cat)
                        if notebook_key:
                            notebook[notebook_key].append(entry)
                    notebook["_last_result"] = correct_result
                    print(f"[AUTO_COMMIT_ROLLBACK] {action_type} produced {len(new_entries)} structured entries", flush=True)

                scratchpad, step_n, step_times, hits, total = _commit_step(
                    correct_action, correct_result, notebook,
                    scratchpad, step_n, step_times, start_time, hits, total
                )

                rollback=False

                if (action_type == "Planner"
                        and _should_allow_planner(notebook, days, step_n)):
                    set_query_context(state.get("query_idx", -1))
                    final_plan_text = generate_final_plan(
                        notebook, state["query"], target_llm,
                        days=days, org=org, dest=dest, budget=budget  # ← KEY FIX
                    )
                    plan_structured = parse_plan_to_days(final_plan_text, days)
                    finished = True

        except Exception:
            pass

    # ── Force finish at MAX_STEPS ─────────────────────────────────────────────
    if step_n > MAX_STEPS and not finished:
        finished = True
        if not final_plan_text:
            set_query_context(state.get("query_idx", -1))
            final_plan_text = generate_final_plan(
                notebook, state["query"], target_llm,
                days=days, org=org, dest=dest, budget=budget  # ← KEY FIX
            )
            plan_structured = parse_plan_to_days(final_plan_text, days)

    # ── Debug print ───────────────────────────────────────────────────────────
    print(f"[commit_rollback] finished={finished}, step_n={step_n}, "
          f"plan_days={len(plan_structured)}, "
          f"plan_text_len={len(final_plan_text)}", flush=True)
    if not final_plan_text:
        print("[commit_rollback] WARNING: final_plan_text is EMPTY", flush=True)

    notebook_str = json.dumps(notebook)

    return {
        "scratchpad":            scratchpad,
        "step_n":                step_n,
        "notebook_content":      notebook_str,
        "checkpoint_scratchpad": scratchpad,
        "checkpoint_step_n":     step_n,
        "checkpoint_notebook":   notebook_str,
        "finished":              finished,
        "final_plan_text":       final_plan_text,
        "plan_structured":       plan_structured,
        "rollback_flag":         False, 
        "rollback_count":        rollback_count,
        "speculation_hits":      hits,
        "speculation_total":     total,
        "step_times":            step_times,
        "token_count_T":         tokens_T,
    }