"""
evaluator_node — Custom ref_info-based plan evaluator.

Replaces TravelPlanner's CSV-dependent evaluators entirely.
Uses validation_ref_info.jsonl (already loaded by tools_wrapper) to validate
entity names, transport, budget, and preferences — no CSV files required.

Implements the same 2-tier logic as the original:
  Tier 1 — Commonsense constraints (is_not_absent + is_valid_sandbox must both
            pass before hard constraints are even checked).
  Tier 2 — Hard constraints (budget, cuisine, room type, transport pref).
"""

import re
import json
import time
from state import AgentState


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_valid_names(ref_info: dict) -> dict:
    """
    Extract all valid entity names from ref_info into normalised sets
    so we can do O(1) sandbox lookups.
    """
    valid = {
        "restaurants": {},   # lower_name → exact_name
        "hotels":      {},
        "attractions": {},
        "flights":     {},   # lower_fn → exact_fn
    }
    for key, val in ref_info.items():
        if not isinstance(val, list):
            continue
        kl = key.lower()
        if "restaurant" in kl:
            for r in val:
                if isinstance(r, dict) and "Name" in r:
                    valid["restaurants"][r["Name"].strip().lower()] = r["Name"].strip()
        elif "accommodation" in kl:
            for h in val:
                if isinstance(h, dict) and "NAME" in h:
                    valid["hotels"][h["NAME"].strip().lower()] = h["NAME"].strip()
        elif "attraction" in kl:
            for a in val:
                if isinstance(a, dict) and "Name" in a:
                    valid["attractions"][a["Name"].strip().lower()] = a["Name"].strip()
        elif "flight" in kl:
            for f in val:
                if isinstance(f, dict) and "Flight Number" in f:
                    fn = f["Flight Number"].strip()
                    valid["flights"][fn.lower()] = fn
    return valid


def _name_from_field(field_val: str) -> str:
    """'Cafe Maple Street, Charlotte' → 'cafe maple street'"""
    if not field_val or field_val.strip() in ("-", "None", "none", ""):
        return ""
    return field_val.split(",")[0].strip().lower()


def _field_is_empty(val: str) -> bool:
    return not val or val.strip() in ("-", "None", "none", "")


# ── Commonsense checks ────────────────────────────────────────────────────────

def _check_not_absent(plan: list, days: int) -> tuple:
    issues = []
    for day in plan:
        n = int(day.get("day", 0))
        current_city = day.get("current_city", "").lower()
        is_travel_day = "from " in current_city
        is_last = (n == days)

        def chk(field, label):
            if _field_is_empty(day.get(field, "-")):
                issues.append(f"Day {n}: missing {label}")

        # Transport required on travel days only
        if is_travel_day:
            chk("transportation", "transportation")

        # Accommodation required on all days except last
        if not is_last:
            chk("accommodation", "accommodation")

        # Meals and attraction required ONLY on non-travel days
        if not is_travel_day:
            chk("breakfast", "breakfast")
            chk("lunch",     "lunch")
            chk("dinner",    "dinner")
            chk("attraction", "attraction")

    ok = len(issues) == 0
    return ok, "; ".join(issues[:5]) if issues else "OK"


def _check_sandbox(plan: list, valid_names: dict) -> tuple:
    """
    Every named entity in the plan must exist in ref_info (the database).
    Partial / fuzzy matching is used so minor LLM casing variations still pass.
    """
    if not any(valid_names.values()):
        return True, "ref_info empty — skipping sandbox check"

    issues = []

    def is_known(name: str, name_dict: dict) -> bool:
        if not name:
            return True
        # exact match
        if name in name_dict:
            return True
        # substring match (handles truncation)
        for k in name_dict:
            if name in k or k in name:
                return True
        return False

    for day in plan:
        n = day.get("day", "?")

        # Meals
        for meal in ("breakfast", "lunch", "dinner"):
            nm = _name_from_field(day.get(meal, "-"))
            if nm and not is_known(nm, valid_names["restaurants"]):
                issues.append(f"Day {n} {meal}: '{nm}' not in DB")

        # Accommodation
        nm = _name_from_field(day.get("accommodation", "-"))
        if nm and not is_known(nm, valid_names["hotels"]):
            issues.append(f"Day {n} accommodation: '{nm}' not in DB")

        # Attraction
        nm = _name_from_field(day.get("attraction", "-"))
        if nm and not is_known(nm, valid_names["attractions"]):
            issues.append(f"Day {n} attraction: '{nm}' not in DB")

        # Flight numbers embedded in transportation
        transport = day.get("transportation", "-")
        if not _field_is_empty(transport):
            for fn in re.findall(r"F\d{6,8}", transport, re.IGNORECASE):
                if fn.lower() not in valid_names["flights"]:
                    issues.append(f"Day {n} transport: flight '{fn}' not in DB")

    ok = len(issues) == 0
    return ok, "; ".join(issues[:5]) if issues else "OK"


def _check_transport_consistency(plan: list) -> tuple:
    """No plan may mix Flight with self-driving or taxi."""
    modes = set()
    for day in plan:
        t = day.get("transportation", "-")
        if _field_is_empty(t):
            continue
        tl = t.lower()
        if re.search(r"flight|f\d{6}", tl):
            modes.add("flight")
        if "self-driving" in tl or "self driving" in tl:
            modes.add("self-driving")
        if "taxi" in tl:
            modes.add("taxi")

    if "flight" in modes and "self-driving" in modes:
        return False, "Mixed flight + self-driving"
    if "flight" in modes and "taxi" in modes:
        return False, "Mixed flight + taxi"
    return True, "OK"


def _check_no_repeated_restaurants(plan: list) -> tuple:
    seen, repeated = [], []
    for day in plan:
        for meal in ("breakfast", "lunch", "dinner"):
            nm = _name_from_field(day.get(meal, "-"))
            if nm:
                if nm in seen:
                    repeated.append(nm)
                else:
                    seen.append(nm)
    ok = len(repeated) == 0
    return ok, f"Repeated: {repeated}" if repeated else "OK"


def _check_no_repeated_attractions(plan: list) -> tuple:
    seen, repeated = [], []
    for day in plan:
        nm = _name_from_field(day.get("attraction", "-"))
        if nm:
            if nm in seen:
                repeated.append(nm)
            else:
                seen.append(nm)
    ok = len(repeated) == 0
    return ok, f"Repeated: {repeated}" if repeated else "OK"


def _check_same_accommodation(plan: list, days: int) -> tuple:
    """All non-last days should use the same hotel."""
    night_hotels = []
    for day in plan:
        n = int(day.get("day", 0))
        if n == days:
            continue
        nm = _name_from_field(day.get("accommodation", "-"))
        if nm:
            night_hotels.append(nm)
    if len(set(night_hotels)) <= 1:
        return True, "OK"
    return False, f"Different hotels across nights: {set(night_hotels)}"


# ── Hard constraint checks ────────────────────────────────────────────────────

def _check_budget(plan: list, ref_info: dict, query_data: dict) -> tuple:
    budget  = int(query_data.get("budget", 999999))
    people  = int(query_data.get("people_number", 1))
    days    = int(query_data.get("days", 3))
    nights  = days - 1

    if budget >= 999998:
        return True, "No budget constraint"

    total = 0.0

    # Accommodation: find the chosen hotel in ref_info and add its price × nights × people
    chosen_hotel = ""
    for day in plan:
        n = _name_from_field(day.get("accommodation", "-"))
        if n:
            chosen_hotel = n
            break

    if chosen_hotel:
        for key, val in ref_info.items():
            if "accommodation" not in key.lower() or not isinstance(val, list):
                continue
            for h in val:
                if isinstance(h, dict) and "NAME" in h:
                    if h["NAME"].strip().lower() == chosen_hotel:
                        try:
                            total += float(h.get("price", 0)) * nights * people
                        except Exception:
                            pass

    # Flights: find every flight number in transport fields
    for day in plan:
        t = day.get("transportation", "-")
        if _field_is_empty(t):
            continue
        for fn in re.findall(r"F\d{6,8}", t, re.IGNORECASE):
            for key, val in ref_info.items():
                if "flight" not in key.lower() or not isinstance(val, list):
                    continue
                for f in val:
                    if isinstance(f, dict) and f.get("Flight Number", "").upper() == fn.upper():
                        try:
                            total += float(f.get("Price", 0)) * people
                        except Exception:
                            pass

    if total == 0:
        return True, "Could not estimate cost"

    ok = total <= budget
    return ok, f"Est. ${total:.0f} vs budget ${budget} for {people} person(s)"


def _check_cuisine(plan: list, ref_info: dict, local_constraint: dict) -> tuple:
    cuisine_pref = (local_constraint.get("cuisine") or "").strip().lower()
    if not cuisine_pref or cuisine_pref in ("none", "null", ""):
        return None, "No cuisine constraint"

    # Build {restaurant_lower_name: cuisines_lower} index
    cuisine_map = {}
    for key, val in ref_info.items():
        if "restaurant" not in key.lower() or not isinstance(val, list):
            continue
        for r in val:
            if isinstance(r, dict) and "Name" in r:
                cuisine_map[r["Name"].strip().lower()] = r.get("Cuisines", "").lower()

    for day in plan:
        for meal in ("breakfast", "lunch", "dinner"):
            nm = _name_from_field(day.get(meal, "-"))
            if nm and cuisine_pref in cuisine_map.get(nm, ""):
                return True, f"Found {cuisine_pref} cuisine"

    return False, f"No restaurant with cuisine '{cuisine_pref}' found in plan"


def _check_room_type(plan: list, ref_info: dict, local_constraint: dict) -> tuple:
    room_pref = (local_constraint.get("room type") or "").strip().lower()
    if not room_pref or room_pref in ("none", "null", ""):
        return None, "No room type constraint"

    hotel_map = {}
    for key, val in ref_info.items():
        if "accommodation" not in key.lower() or not isinstance(val, list):
            continue
        for h in val:
            if isinstance(h, dict) and "NAME" in h:
                hotel_map[h["NAME"].strip().lower()] = h.get("room type", "").lower()

    for day in plan:
        nm = _name_from_field(day.get("accommodation", "-"))
        if nm and room_pref in hotel_map.get(nm, ""):
            return True, f"Room type '{room_pref}' found"

    return False, f"No accommodation with room type '{room_pref}' in plan"


def _check_transport_pref(plan: list, local_constraint: dict) -> tuple:
    pref = (local_constraint.get("transportation") or "").strip().lower()
    if not pref or pref in ("none", "null", ""):
        return None, "No transport constraint"

    for day in plan:
        t = (day.get("transportation") or "").lower()
        if pref == "flight" and re.search(r"flight|f\d{6}", t):
            return True, "Flight found"
        if pref in ("self-driving", "self driving") and "self" in t:
            return True, "Self-driving found"
        if pref == "taxi" and "taxi" in t:
            return True, "Taxi found"

    return False, f"Required transport '{pref}' not found in plan"


# ── Main node ─────────────────────────────────────────────────────────────────

def evaluator_node(state: AgentState) -> dict:
    plan       = state.get("plan_structured", [])
    total_time = time.time() - state.get("start_time", time.time())

    if not plan:
        print(f"[evaluator] Query {state.get('query_idx','?')}: no plan — scoring 0")
        return {
            "commonsense_score": 0.0,
            "hard_score":        0.0,
            "final_pass":        False,
            "total_time":        round(total_time, 2),
        }

    query_idx = state.get("query_idx", -1)
    days      = int(state.get("days", 3))

    # Pull ref_info for this query
    from tools_wrapper import _ref_info_list
    ref_info = _ref_info_list[query_idx] if 0 <= query_idx < len(_ref_info_list) else {}

    valid_names = _build_valid_names(ref_info)

    local_constraint = state.get("local_constraint", {})
    if not isinstance(local_constraint, dict):
        local_constraint = {}

    query_data = {
        "org":                  state.get("org", ""),
        "dest":                 state.get("dest", ""),
        "days":                 days,
        "visiting_city_number": int(state.get("visiting_city_number", 1)),
        "date":                 state.get("date", []),
        "people_number":        int(state.get("people_number", 1)),
        "local_constraint":     local_constraint,
        "budget":               int(state.get("budget", 999999)),
        "level":                state.get("level", "easy"),
    }

    # ── Commonsense checks ────────────────────────────────────────────────────
    cs_results = {}

    ok, msg = _check_not_absent(plan, days)
    cs_results["is_not_absent"] = [ok, msg]

    ok, msg = _check_sandbox(plan, valid_names)
    cs_results["is_valid_information_in_sandbox"] = [ok, msg]

    ok, msg = _check_transport_consistency(plan)
    cs_results["is_valid_transportation"] = [ok, msg]

    ok, msg = _check_no_repeated_restaurants(plan)
    cs_results["is_not_repetitive_restaurant"] = [ok, msg]

    ok, msg = _check_no_repeated_attractions(plan)
    cs_results["is_not_repetitive_attraction"] = [ok, msg]

    ok, msg = _check_same_accommodation(plan, days)
    cs_results["is_same_accommodation"] = [ok, msg]

    cs_checks = [v for v in cs_results.values() if v[0] is not None]
    cs_passed  = sum(1 for v in cs_checks if v[0] is True)
    commonsense_score = cs_passed / len(cs_checks) if cs_checks else 0.0

    # ── Hard constraints — only evaluated if tier-1 keys pass ────────────────
    absent_ok  = cs_results["is_not_absent"][0]
    sandbox_ok = cs_results["is_valid_information_in_sandbox"][0]

    hc_results = {}
    if absent_ok and sandbox_ok:
        ok, msg = _check_budget(plan, ref_info, query_data)
        hc_results["is_within_budget"] = [ok, msg]

        ok, msg = _check_cuisine(plan, ref_info, local_constraint)
        if ok is not None:
            hc_results["is_valid_cuisine"] = [ok, msg]

        ok, msg = _check_room_type(plan, ref_info, local_constraint)
        if ok is not None:
            hc_results["is_valid_room_type"] = [ok, msg]

        ok, msg = _check_transport_pref(plan, local_constraint)
        if ok is not None:
            hc_results["is_valid_transport_pref"] = [ok, msg]

    hc_checks = [v for v in hc_results.values() if v[0] is not None]
    hc_passed  = sum(1 for v in hc_checks if v[0] is True)
    hard_score = (hc_passed / len(hc_checks)) if hc_checks else 1.0

    final_pass = (commonsense_score == 1.0 and hard_score == 1.0)

    # ── Debug logging ─────────────────────────────────────────────────────────
    print(
        f"[evaluator] Q{query_idx}: "
        f"CS={commonsense_score:.0%} ({cs_passed}/{len(cs_checks)})  "
        f"HC={hard_score:.0%} ({hc_passed}/{len(hc_checks)})  "
        f"Pass={final_pass}"
    )
    all_checks = {**cs_results, **hc_results}
    for check, result in all_checks.items():
        if isinstance(result, list) and result[0] is False:
            print(f"  ✗ {check}: {result[1]}")

    return {
        "commonsense_score": round(commonsense_score, 4),
        "hard_score":        round(hard_score,        4),
        "final_pass":        final_pass,
        "total_time":        round(total_time, 2),
    }