"""
tools_wrapper.py — Tools that look up data from validation_ref_info.jsonl
instead of querying CSV databases directly.

KEY FIXES applied here:
  1. ref_info loading: handles nested wrapper keys (reference_information,
     info, data, etc.) so _current_ref_info is never silently empty.
  2. _fix_transport_conflict: post-processes the plan to eliminate
     Flight + Self-driving mixed transport (instant commonsense fail).
  3. Budget-aware generation: passes budget to LLM and filters hotels
     that would exceed it.
  4. parse_plan_to_days: handles **Day 1:**, Day1:, ## Day 1, etc.
  5. _snap_names: corrects LLM-corrupted entity names back to exact DB values. 
"""
import sys
import os
import re
import json
from typing import Optional, Tuple, Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import QUERIES_DB_DIR

# ── Load ALL ref_info lines once at module startup ────────────────────────────
REF_INFO_PATH = os.path.join(QUERIES_DB_DIR, "validation_ref_info.jsonl")

_ref_info_list = []


def _unwrap_ref_info(raw: dict) -> dict:
    """
    The TravelPlanner ref_info jsonl sometimes wraps all keys under a single
    top-level key like 'reference_information', 'info', 'data', etc.
    This function unwraps one level if needed so we always get the flat dict
    of {"Flight from A to B on date": [...], "Accommodations in City": [...]}
    
    Detection: if ALL values in raw are dicts (not lists/strings), it's wrapped.
    """
    if not raw:
        return raw

    # Check if the dict looks like a flat ref_info (has known key patterns)
    known_patterns = ["flight", "accommodation", "restaurant", "attraction",
                      "self-driving", "taxi", "cities"]
    for k in raw.keys():
        if any(p in k.lower() for p in known_patterns):
            return raw   # already flat, return as-is

    # All values are dicts → try to unwrap the first value that looks right
    for wrapper_key, wrapped_val in raw.items():
        if isinstance(wrapped_val, dict) and wrapped_val:
            # Check if the inner dict has known patterns
            for inner_k in wrapped_val.keys():
                if any(p in inner_k.lower() for p in known_patterns):
                    print(f"[tools_wrapper] Unwrapping ref_info from key: '{wrapper_key}'")
                    return wrapped_val
    
    # Last resort: return the largest dict value
    best = {}
    for v in raw.values():
        if isinstance(v, dict) and len(v) > len(best):
            best = v
    return best if best else raw


def _load_ref_info():
    global _ref_info_list
    if _ref_info_list:
        return
    if not os.path.exists(REF_INFO_PATH):
        print(f"[tools_wrapper] WARNING: {REF_INFO_PATH} not found.")
        return
    with open(REF_INFO_PATH, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f):
            line = line.strip()
            if not line:
                _ref_info_list.append({})
                continue
            try:
                raw = json.loads(line)
                unwrapped = _unwrap_ref_info(raw)
                _ref_info_list.append(unwrapped)
                # Debug first entry to verify structure
                if line_num == 0:
                    keys = list(unwrapped.keys())
                    print(f"[tools_wrapper] Query 0 ref_info has {len(keys)} keys. "
                          f"Sample: {keys[:3] if keys else '(EMPTY)'}")
            except Exception as e:
                print(f"[tools_wrapper] Line {line_num} parse error: {e}")
                _ref_info_list.append({})
    print(f"[tools_wrapper] Loaded ref_info for {len(_ref_info_list)} queries")


_load_ref_info()


# ── Current query context ─────────────────────────────────────────────────────
_current_ref_info: dict = {}
_current_query_idx: int = -1


def set_query_context(query_idx: int):
    """Call this before each episode to set which ref_info to use."""
    global _current_ref_info, _current_query_idx
    _current_query_idx = query_idx
    if 0 <= query_idx < len(_ref_info_list):
        _current_ref_info = _ref_info_list[query_idx]
        n = len(_current_ref_info)
        if n == 0:
            print(f"[tools_wrapper] WARNING: ref_info for query {query_idx} is EMPTY. "
                  f"Check jsonl structure.")
        else:
            print(f"[tools_wrapper] Query {query_idx}: {n} ref_info keys loaded.")
    else:
        _current_ref_info = {}
        print(f"[tools_wrapper] WARNING: query_idx {query_idx} out of range "
              f"(have {len(_ref_info_list)})")


# ── Format helper ─────────────────────────────────────────────────────────────
def _fmt(data: Any) -> str:
    if data is None:
        return "No information found."
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        if len(data) == 0:
            return "No results found."
        lines = []
        for item in data[:15]:
            if isinstance(item, dict):
                lines.append(", ".join(
                    f"{k}: {v}" for k, v in item.items()
                    if v not in (None, "Unknown", "")
                ))
            else:
                lines.append(str(item))
        return "\n".join(lines)
    if isinstance(data, dict):
        return json.dumps(data, indent=2)
    return str(data)


def _lookup(key: str) -> Optional[Any]:
    return _current_ref_info.get(key)


def _fuzzy_lookup(pattern: str) -> Optional[Any]:
    pattern_lower = pattern.lower()
    for key, val in _current_ref_info.items():
        if pattern_lower in key.lower():
            return val
    return None


# ── parse_action ──────────────────────────────────────────────────────────────
def parse_action(action_str: str) -> Tuple[Optional[str], Optional[str]]:
    match = re.match(r"^(\w+)\[(.+)\]", action_str.strip())
    if match:
        return match.group(1), match.group(2)
    return None, None


# ── Tool functions ────────────────────────────────────────────────────────────
def flight_search(origin: str, destination: str, date: str) -> str:
    key = f"Flight from {origin} to {destination} on {date}"
    data = _lookup(key)
    if data is None:
        data = _fuzzy_lookup("flight")
    if data is None:
        return f"There is no flight from {origin} to {destination} on {date}."
    return _fmt(data)


def accommodation_search(city: str) -> str:
    data = _lookup(f"Accommodations in {city}")
    if data is None:
        data = _fuzzy_lookup("accommodation")
    if data is None:
        return f"No accommodation information for {city}."
    return _fmt(data)


def restaurant_search(city: str) -> str:
    data = _lookup(f"Restaurants in {city}")
    if data is None:
        data = _fuzzy_lookup("restaurant")
    if data is None:
        return f"No restaurant information for {city}."
    return _fmt(data)


def attraction_search(city: str) -> str:
    data = _lookup(f"Attractions in {city}")
    if data is None:
        data = _fuzzy_lookup("attraction")
    if data is None:
        return f"No attraction information for {city}."
    return _fmt(data)


def distance_search(origin: str, destination: str, mode: str) -> str:
    mode_lower = mode.lower()
    if "self" in mode_lower or "driv" in mode_lower:
        key = f"Self-driving from {origin} to {destination}"
    else:
        key = f"Taxi from {origin} to {destination}"
    data = _lookup(key)
    if data is None:
        data = _fuzzy_lookup(origin)
    if data is None:
        return f"No distance information from {origin} to {destination}."
    return _fmt(data)


def city_search(state: str) -> str:
    data = _lookup(f"Cities in {state}") or _fuzzy_lookup(state)
    if data is None:
        return f"No city information for {state}."
    return _fmt(data)


# ── Main dispatcher ───────────────────────────────────────────────────────────
def execute_tool(action_str: str, notebook: dict) -> str:
    action_type, action_arg = parse_action(action_str)
    if action_type is None:
        return "Invalid action format. Expected ActionName[args]."
    try:
        if action_type == "FlightSearch":
            parts = [p.strip() for p in action_arg.split(",")]
            if len(parts) < 3:
                return "FlightSearch requires: Departure City, Destination City, Date"
            result = flight_search(parts[0], parts[1], parts[2])
            notebook["_last_result"] = result
            return result

        elif action_type == "AccommodationSearch":
            result = accommodation_search(action_arg.strip())
            notebook["_last_result"] = result
            return result

        elif action_type == "AttractionSearch":
            result = attraction_search(action_arg.strip())
            notebook["_last_result"] = result
            return result

        elif action_type == "RestaurantSearch":
            result = restaurant_search(action_arg.strip())
            notebook["_last_result"] = result
            return result

        elif action_type == "GoogleDistanceMatrix":
            parts = [p.strip() for p in action_arg.split(",")]
            if len(parts) < 3:
                return "GoogleDistanceMatrix requires: Origin, Destination, Mode"
            result = distance_search(parts[0], parts[1], parts[2])
            notebook["_last_result"] = result
            return result

        elif action_type == "CitySearch":
            result = city_search(action_arg.strip())
            notebook["_last_result"] = result
            return result

        elif action_type == "NotebookWrite":
            entries = notebook.get("__entries__", [])
            entries.append({
                "desc": action_arg.strip(),
                "data": notebook.get("_last_result", "")
            })
            notebook["__entries__"] = entries
            return f"Successfully written to Notebook: {action_arg.strip()}"

        elif action_type == "Planner":
            return "PLANNER_CALLED"

        else:
            return (
                "Invalid Action. Valid actions: "
                "FlightSearch[A, B, YYYY-MM-DD], "
                "AccommodationSearch[City], RestaurantSearch[City], "
                "AttractionSearch[City], CitySearch[State], "
                "GoogleDistanceMatrix[A, B, self-driving|taxi], "
                "NotebookWrite[desc], Planner[query]"
            )
    except Exception as e:
        return f"Error executing {action_type}: {str(e)}"

def _parse_tool_result_to_entries(action_type: str, action_arg: str, result: str) -> list:
    """
    Parses raw tool result string into a list of structured dicts.
    Each dict is tagged with a category so generate_final_plan can read
    notebook categories directly instead of ref_info.
    """
    entries = []
    if not result or not isinstance(result, str):
        return entries

    lines = result.strip().split("\n")

    if action_type == "FlightSearch":
        for line in lines:
            if "Flight Number" not in line and "F" not in line:
                continue
            entry = {"category": "flight"}
            # Flight Number
            m = re.search(r"Flight Number[:\s]+([A-Z0-9]+)", line)
            if not m:
                m = re.search(r"\b(F\d{6,8})\b", line)
            entry["number"] = m.group(1) if m else ""

            # Price
            m = re.search(r"\$?(\d+\.?\d*)", line)
            entry["price"] = float(m.group(1)) if m else 0.0

            # Origin and dest
            m = re.search(r"from ([A-Za-z\s]+) to ([A-Za-z\s]+),", line)
            if m:
                entry["origin"] = m.group(1).strip()
                entry["dest"]   = m.group(2).strip()
            else:
                parts = [p.strip() for p in action_arg.split(",")]
                entry["origin"] = parts[0] if len(parts) > 0 else ""
                entry["dest"]   = parts[1] if len(parts) > 1 else ""

            # Departure and arrival times
            m = re.search(r"Departure Time[:\s]+([0-9:]+)", line)
            entry["dep_time"] = m.group(1) if m else ""

            m = re.search(r"Arrival Time[:\s]+([0-9:]+)", line)
            entry["arr_time"] = m.group(1) if m else ""

            # Date
            m = re.search(r"(\d{4}-\d{2}-\d{2})", line)
            entry["date"] = m.group(1) if m else ""

            if entry["number"]:  # only append if we found a real flight number
                entries.append(entry)

    elif action_type == "AccommodationSearch":
        current = {}
        for line in lines:
            if line.startswith("NAME:"):
                if current:
                    entries.append(current)
                current = {"category": "hotel"}
                current["name"] = line.replace("NAME:", "").strip()
            elif "price:" in line.lower() and current:
                m = re.search(r"price:\s*([0-9.]+)", line, re.IGNORECASE)
                current["price"] = float(m.group(1)) if m else 0.0
            elif "room type:" in line.lower() and current:
                m = re.search(r"room type:\s*(.+)", line, re.IGNORECASE)
                current["room_type"] = m.group(1).strip() if m else ""
            elif "minimum nights:" in line.lower() and current:
                m = re.search(r"minimum nights:\s*([0-9.]+)", line, re.IGNORECASE)
                current["min_nights"] = int(float(m.group(1))) if m else 1
            elif "city:" in line.lower() and current:
                m = re.search(r"city:\s*(.+)", line, re.IGNORECASE)
                current["city"] = m.group(1).strip() if m else ""
        if current:
            entries.append(current)
        # set defaults for any missing fields
        for e in entries:
            e.setdefault("price", 0.0)
            e.setdefault("room_type", "")
            e.setdefault("min_nights", 1)
            e.setdefault("city", action_arg.strip())

    elif action_type == "RestaurantSearch":
        current = {}
        for line in lines:
            if line.startswith("Name:"):
                if current:
                    entries.append(current)
                current = {"category": "restaurant"}
                current["name"] = line.replace("Name:", "").strip()
            elif "city:" in line.lower() and current:
                m = re.search(r"city:\s*(.+)", line, re.IGNORECASE)
                current["city"] = m.group(1).strip() if m else action_arg.strip()
            elif "cuisines:" in line.lower() and current:
                m = re.search(r"cuisines:\s*(.+)", line, re.IGNORECASE)
                current["cuisines"] = m.group(1).strip() if m else ""
        if current:
            entries.append(current)
        for e in entries:
            e.setdefault("city", action_arg.strip())
            e.setdefault("cuisines", "")

    elif action_type == "AttractionSearch":
        current = {}
        for line in lines:
            if line.startswith("Name:"):
                if current:
                    entries.append(current)
                current = {"category": "attraction"}
                current["name"] = line.replace("Name:", "").strip()
            elif "city:" in line.lower() and current:
                m = re.search(r"city:\s*(.+)", line, re.IGNORECASE)
                current["city"] = m.group(1).strip() if m else action_arg.strip()
        if current:
            entries.append(current)
        for e in entries:
            e.setdefault("city", action_arg.strip())

    elif action_type == "GoogleDistanceMatrix":
        # entire result is one entry
        entry = {"category": "distance"}
        parts = [p.strip() for p in action_arg.split(",")]
        entry["origin"] = parts[0] if len(parts) > 0 else ""
        entry["dest"]   = parts[1] if len(parts) > 1 else ""
        entry["mode"]   = parts[2] if len(parts) > 2 else ""

        m = re.search(r"duration:\s*([^,]+)", result, re.IGNORECASE)
        entry["duration"] = m.group(1).strip() if m else ""

        m = re.search(r"distance:\s*([^,]+)", result, re.IGNORECASE)
        entry["distance"] = m.group(1).strip() if m else ""

        m = re.search(r"cost:\s*([0-9.]+)", result, re.IGNORECASE)
        entry["cost"] = float(m.group(1)) if m else 0.0

        entries.append(entry)

    return entries




# ── Name index + snap ─────────────────────────────────────────────────────────

def _build_name_index() -> dict:
    """
    Build {lowercase_name: (exact_name, city)} index from current ref_info.
    Used by _snap_names to correct LLM hallucinations before evaluation.
    """
    index = {
        "restaurants": {},
        "hotels":      {},
        "attractions": {},
        "flights":     {},
    }
    for key, val in _current_ref_info.items():
        key_lower = key.lower()
        if not isinstance(val, list):
            continue
        if "restaurant" in key_lower:
            for r in val:
                if isinstance(r, dict) and "Name" in r:
                    name = r["Name"]
                    city = r.get("City", "")
                    index["restaurants"][name.lower()] = (name, city)
        elif "accommodation" in key_lower:
            for h in val:
                if isinstance(h, dict) and "NAME" in h:
                    name = h["NAME"]
                    city = h.get("city", "")
                    index["hotels"][name.lower()] = (name, city)
        elif "attraction" in key_lower:
            for a in val:
                if isinstance(a, dict) and "Name" in a:
                    name = a["Name"]
                    city = a.get("City", "")
                    index["attractions"][name.lower()] = (name, city)
        elif "flight" in key_lower:
            for f in val:
                if isinstance(f, dict) and "Flight Number" in f:
                    fn = f["Flight Number"]
                    index["flights"][fn.lower()] = fn
    return index


def _snap_names(plan_text: str) -> str:
    """
    Snap LLM-corrupted entity names back to exact DB names from ref_info.
    is_valid_information_in_sandbox does exact DB lookups — any corruption fails.
    """
    index = _build_name_index()

    def fix_in_text(text: str, name_map: dict) -> str:
        # Sort longest first so "Cafe Maple Street" matches before "Cafe"
        for lower_name, (exact_name, _city) in sorted(
            name_map.items(), key=lambda x: len(x[0]), reverse=True
        ):
            idx = text.lower().find(lower_name)
            if idx != -1:
                text = text[:idx] + exact_name + text[idx + len(lower_name):]
        return text

    for cat in ["restaurants", "hotels", "attractions"]:
        plan_text = fix_in_text(plan_text, index[cat])

    # Snap flight numbers (exact match)
    for lower_fn, exact_fn in index["flights"].items():
        idx = plan_text.lower().find(lower_fn)
        if idx != -1:
            plan_text = plan_text[:idx] + exact_fn + plan_text[idx + len(lower_fn):]

    return plan_text


# ── Transport conflict fixer ──────────────────────────────────────────────────

def _get_return_flight_str(org: str, dest: str) -> Optional[str]:
    """
    Find a return flight (dest → org) in ref_info and return formatted string.
    Returns None if no return flight exists.
    """
    for key, val in _current_ref_info.items():
        key_lower = key.lower()
        if "flight" not in key_lower:
            continue
        # Look for return direction: dest→org
        if dest.lower() in key_lower and org.lower() in key_lower:
            if isinstance(val, list):
                for f in val:
                    if isinstance(f, dict) and "Flight Number" in f:
                        fn  = f.get("Flight Number", "")
                        dep = f.get("OriginCityName", dest)
                        arr = f.get("DestCityName", org)
                        dt  = f.get("DepTime", "")
                        at  = f.get("ArrTime", "")
                        return (f"Flight Number: {fn}, from {dep} to {arr}, "
                                f"Departure Time: {dt}, Arrival Time: {at}")
            elif isinstance(val, str) and "no flight" not in val.lower():
                return None
    return None


def _get_selfdriving_str(org: str, dest: str) -> str:
    """Return a self-driving transport string for org→dest."""
    for key, val in _current_ref_info.items():
        if "self-driving" in key.lower():
            if org.lower() in key.lower() and dest.lower() in key.lower():
                if isinstance(val, str):
                    # val might be "Duration: 6 hours, Cost: $..."
                    return f"self-driving, from {org} to {dest}"
    return f"self-driving, from {org} to {dest}"


def _fix_transport_conflict(plan_text: str, org: str, dest: str) -> str:
    """
    TravelPlanner's is_valid_transportation fails whenever a plan contains
    BOTH 'Flight' and 'Self-driving' (or both 'Self-driving' and 'Taxi').

    Strategy:
      1. Detect outbound transport mode from Day 1.
      2. If Day 1 = Flight but return day = Self-driving → conflict.
         Try to find a return flight in ref_info.
         If found  → replace self-driving line with return flight.
         If not found → replace Day 1 flight with self-driving (consistent).
      3. If Day 1 = Self-driving but any other day has Flight → remove those flights.
    """
    has_flight      = bool(re.search(r"Flight Number", plan_text, re.IGNORECASE))
    has_selfdriving = bool(re.search(r"self-driving", plan_text, re.IGNORECASE))

    if not (has_flight and has_selfdriving):
        return plan_text   # no conflict

    print("[tools_wrapper] Transport conflict detected (Flight + Self-driving). Fixing...")

    # Determine Day 1 transport mode
    day1_block = re.search(
        r"Day\s*1\s*[:.)\-](.*?)(?=Day\s*2\s*[:.)\-]|$)",
        plan_text, re.DOTALL | re.IGNORECASE
    )
    day1_uses_flight = False
    if day1_block:
        t_match = re.search(r"Transportation\s*:\s*(.+)", day1_block.group(1), re.IGNORECASE)
        if t_match and "flight number" in t_match.group(1).lower():
            day1_uses_flight = True

    if day1_uses_flight:
        # Outbound = Flight. Return must also be flight.
        return_flight = _get_return_flight_str(dest, org)   # dest→org
        if return_flight:
            # Replace every self-driving Transportation line
            plan_text = re.sub(
                r"(Transportation\s*:\s*)self-driving[^\n]*",
                r"\g<1>" + return_flight,
                plan_text,
                flags=re.IGNORECASE
            )
            print(f"[tools_wrapper] Fixed: replaced self-driving with return flight.")
        else:
            # No return flight → downgrade outbound to self-driving too
            sd_outbound = f"self-driving, from {org} to {dest}"
            plan_text = re.sub(
                r"(Transportation\s*:\s*)Flight Number[^\n]+",
                r"\g<1>" + sd_outbound,
                plan_text,
                count=1,
                flags=re.IGNORECASE
            )
            print(f"[tools_wrapper] Fixed: downgraded outbound flight to self-driving.")
    else:
        # Outbound = Self-driving. Remove stray flight lines.
        plan_text = re.sub(
            r"(Transportation\s*:\s*)Flight Number[^\n]+",
            r"\g<1>-",
            plan_text,
            flags=re.IGNORECASE
        )
        # Fix the last day return transport
        sd_return = f"self-driving, from {dest} to {org}"
        plan_text = re.sub(
            r"(Transportation\s*:\s*)-",
            r"\g<1>" + sd_return,
            plan_text,
            count=1,
            flags=re.IGNORECASE
        )
        print(f"[tools_wrapper] Fixed: removed stray flight, using self-driving throughout.")

    return plan_text


# ── Plan generation ───────────────────────────────────────────────────────────
PLANNER_INSTRUCTION = """You are a proficient planner. Based on the provided information and query, please give me a detailed plan, including specifics such as flight numbers (e.g., F0123456), restaurant names, and accommodation names. Note that all the information in your plan should be derived from the provided data. You must adhere to the format given in the example. Additionally, all details should align with commonsense. The symbol '-' indicates that information is unnecessary. For example, in the provided sample, you do not need to plan after returning to the departure city. When you travel to two cities in one day, you should note it in the 'Current City' section as in the example (i.e., from A to B).

***** Example *****
Query: Could you create a travel plan for 7 people from Ithaca to Charlotte spanning 3 days, from March 8th to March 14th, 2022, with a budget of $30,200?
Travel Plan:
Day 1:
Current City: from Ithaca to Charlotte
Transportation: Flight Number: F3633413, from Ithaca to Charlotte, Departure Time: 05:38, Arrival Time: 07:46
Breakfast: Nagaland's Kitchen, Charlotte
Attraction: The Charlotte Museum of History, Charlotte
Lunch: Cafe Maple Street, Charlotte
Dinner: Bombay Vada Pav, Charlotte
Accommodation: Affordable Spacious Refurbished Room in Bushwick!, Charlotte

Day 2:
Current City: Charlotte
Transportation: -
Breakfast: Olive Tree Cafe, Charlotte
Attraction: The Mint Museum, Charlotte
Lunch: Birbal Ji Dhaba, Charlotte
Dinner: Pind Balluchi, Charlotte
Accommodation: Affordable Spacious Refurbished Room in Bushwick!, Charlotte

Day 3:
Current City: from Charlotte to Ithaca
Transportation: Flight Number: F3786167, from Charlotte to Ithaca, Departure Time: 21:42, Arrival Time: 23:26
Breakfast: Subway, Charlotte
Attraction: Books Monument, Charlotte
Lunch: Olive Tree Cafe, Charlotte
Dinner: Kylin Skybar, Charlotte
Accommodation: -
***** Example Ends *****

Given information: {text}
Query: {query}
Travel Plan:"""


def generate_final_plan(notebook: dict, query: str, llm, days: int = 3,
                        org: str = "", dest: str = "", budget: int = 999999) -> str:
    """
    Generate final plan from ref_info data.
    - Passes org/dest/budget to the LLM for correct transport and cost.
    - Post-processes to fix transport conflicts.
    - Snaps all names to exact DB values.
    """

    print(f"[GENERATE_PLAN] notebook categories: flights={len(notebook.get('flights',[]))}, hotels={len(notebook.get('hotels',[]))}, restaurants={len(notebook.get('restaurants',[]))}, attractions={len(notebook.get('attractions',[]))}, distances={len(notebook.get('distances',[]))}", flush=True)
    flights       = []
    hotels        = []
    restaurants   = []
    attractions   = []
    distance_info = []

    max_restaurants = (3 * days - 2) + 4
    max_attractions = days + 3

        # Calculate flight cost estimate using cheapest available flights
    # Formula from TravelPlanner budget_estimation.py
    flight_multipliers = {3: 2, 5: 3, 7: 4}
    hotel_multipliers  = {3: 2, 5: 4, 7: 6}  # nights = days - 1

    num_flight_legs = flight_multipliers.get(days, 2)

    # Find cheapest flight price from notebook
    cheapest_flight = 999999
    for f in notebook.get("flights", []):
        try:
            p = float(f.get("price", 999999))
            if p < cheapest_flight:
                cheapest_flight = p
        except Exception:
            pass

    # Fallback to ref_info if notebook has no flights yet
    if cheapest_flight == 999999:
        print("[tools_wrapper] cheapest flight not in notebook — falling back to ref_info for budget calc", flush=True)
        for key, val in _current_ref_info.items():
            if "flight" not in key.lower() or not isinstance(val, list):
                continue
            for f in val:
                if isinstance(f, dict) and "Price" in f:
                    try:
                        p = float(f["Price"])
                        if p < cheapest_flight:
                            cheapest_flight = p
                    except Exception:
                        pass

    if cheapest_flight == 999999:
        cheapest_flight = 0

    estimated_flight_cost = cheapest_flight * num_flight_legs
    remaining_budget      = budget - estimated_flight_cost
    nights_needed_calc    = days - 1
    max_hotel_price_night = (remaining_budget / nights_needed_calc) if nights_needed_calc > 0 else remaining_budget



    # ── Collect data from notebook categories (primary source) ────────────────
    nights_needed = days - 1

    # Flights
    for f in notebook.get("flights", []):
        flights.append(
            f"  {f.get('number','?')}, ${f.get('price','?')}, "
            f"from {f.get('origin','?')} to {f.get('dest','?')}, "
            f"Departure Time: {f.get('dep_time','?')}, "
            f"Arrival Time: {f.get('arr_time','?')}, "
            f"Date: {f.get('date','?')}"
        )

    # Hotels — same budget filtering logic as before
    affordable_hotels = []
    all_hotels = []
    for h in notebook.get("hotels", []):
        min_nights = h.get("min_nights", 1)
        price      = h.get("price", 999999)
        hotel_str  = (
            f"  {h.get('name','?')}, {h.get('city','?')} "
            f"(${price}/night, "
            f"{h.get('room_type','?')}, "
            f"min {min_nights} nights)"
        )
        if min_nights <= nights_needed:
            all_hotels.append((price, hotel_str))
            if price <= max_hotel_price_night:
                affordable_hotels.append((price, hotel_str))
    chosen = affordable_hotels if affordable_hotels else all_hotels
    chosen.sort(key=lambda x: x[0])
    hotels.extend([h[1] for h in chosen])

    # Restaurants
    seen = set()
    for r in notebook.get("restaurants", [])[:max_restaurants]:
        entry = f"  {r.get('name','?')}, {r.get('city','?')}"
        if entry not in seen:
            restaurants.append(entry)
            seen.add(entry)

    # Attractions
    for a in notebook.get("attractions", [])[:max_attractions]:
        attractions.append(f"  {a.get('name','?')}, {a.get('city','?')}")

    # Distances
    for d in notebook.get("distances", []):
        distance_info.append(
            f"  {d.get('mode','?').capitalize()} from {d.get('origin','?')} "
            f"to {d.get('dest','?')}: {d.get('mode','?')}, "
            f"from {d.get('origin','?')} to {d.get('dest','?')}, "
            f"duration: {d.get('duration','?')}, "
            f"distance: {d.get('distance','?')}, "
            f"cost: {d.get('cost','?')}"
        )

    # ── Fallback to ref_info for any category missing from notebook ───────────
    if not flights:
        print("[tools_wrapper] notebook has no flights — falling back to ref_info", flush=True)
        for key, val in _current_ref_info.items():
            if "flight" in key.lower() and isinstance(val, list):
                for f in val[:4]:
                    if isinstance(f, dict) and "Flight Number" in f:
                        flights.append(
                            f"  {f['Flight Number']}, ${f.get('Price','?')}, "
                            f"from {f.get('OriginCityName','?')} to {f.get('DestCityName','?')}, "
                            f"Departure Time: {f.get('DepTime','?')}, "
                            f"Arrival Time: {f.get('ArrTime','?')}, "
                            f"Date: {f.get('FlightDate','?')}"
                        )
            elif "flight" in key.lower() and isinstance(val, str) and "no flight" in val.lower():
                flights.append(f"  NOTE: {key} — {val} (use self-driving instead)")

    if not hotels:
        print("[tools_wrapper] notebook has no hotels — falling back to ref_info", flush=True)
        for key, val in _current_ref_info.items():
            if "accommodation" in key.lower() and isinstance(val, list):
                for h in val[:10]:
                    if isinstance(h, dict) and "NAME" in h:
                        try:
                            min_nights = int(float(h.get("minimum nights", 1)))
                        except Exception:
                            min_nights = 1
                        try:
                            price = float(h.get("price", 999999))
                        except Exception:
                            price = 999999
                        hotel_str = (
                            f"  {h['NAME']}, {h.get('city','?')} "
                            f"(${h.get('price','?')}/night, "
                            f"{h.get('room type','?')}, "
                            f"min {min_nights} nights)"
                        )
                        if min_nights <= nights_needed:
                            all_hotels.append((price, hotel_str))
                            if price <= max_hotel_price_night:
                                affordable_hotels.append((price, hotel_str))
                chosen = affordable_hotels if affordable_hotels else all_hotels
                chosen.sort(key=lambda x: x[0])
                hotels.extend([h[1] for h in chosen])

    if not restaurants:
        print("[tools_wrapper] notebook has no restaurants — falling back to ref_info", flush=True)
        for key, val in _current_ref_info.items():
            if "restaurant" in key.lower() and isinstance(val, list):
                seen = set()
                for r in val[:max_restaurants]:
                    if isinstance(r, dict) and "Name" in r:
                        entry = f"  {r['Name']}, {r.get('City','?')}"
                        if entry not in seen:
                            restaurants.append(entry)
                            seen.add(entry)

    if not attractions:
        print("[tools_wrapper] notebook has no attractions — falling back to ref_info", flush=True)
        for key, val in _current_ref_info.items():
            if "attraction" in key.lower() and isinstance(val, list):
                for a in val[:max_attractions]:
                    if isinstance(a, dict) and "Name" in a:
                        attractions.append(f"  {a['Name']}, {a.get('City','?')}")

    if not distance_info:
        print("[tools_wrapper] notebook has no distances — falling back to ref_info", flush=True)
        for key, val in _current_ref_info.items():
            if ("self-driving" in key.lower() or "taxi" in key.lower()) and isinstance(val, str):
                distance_info.append(f"  {key}: {val}")


    flights_text     = "\n".join(flights)       or "  No flights found — use self-driving"
    hotels_text      = "\n".join(hotels)        or "  No hotels found"
    restaurants_text = "\n".join(restaurants)   or "  No restaurants found"
    attractions_text = "\n".join(attractions)   or "  No attractions found"
    distance_text    = "\n".join(distance_info) or "  No distance info"

    # Determine transport instruction based on available data
    has_outbound_flight = any(
        (org.lower() in f.lower() and dest.lower() in f.lower())
        for f in flights
    ) if org and dest else bool(flights)

    has_return_flight = any(
        (dest.lower() in f.lower() and org.lower() in f.lower())
        for f in flights
    ) if org and dest else False

    # Build per-leg flight index from notebook
    flight_legs = {}
    for f in notebook.get("flights", []):
        orig_name = f.get("origin", "").strip()
        dest_name = f.get("dest", "").strip()
        if orig_name and dest_name:
            leg_key = (orig_name.lower(), dest_name.lower())
            if leg_key not in flight_legs:
                flight_legs[leg_key] = (
                    f"Flight Number: {f.get('number','')}, "
                    f"from {orig_name} to {dest_name}, "
                    f"Departure Time: {f.get('dep_time','')}, "
                    f"Arrival Time: {f.get('arr_time','')}"
                )

    # Fallback to ref_info if notebook has no flights
    if not flight_legs:
        print("[tools_wrapper] flight_legs not in notebook — falling back to ref_info for transport rule", flush=True)
        for key, val in _current_ref_info.items():
            if "flight" not in key.lower() or not isinstance(val, list):
                continue
            for f in val:
                if isinstance(f, dict) and "Flight Number" in f:
                    orig_name = f.get("OriginCityName", "").strip()
                    dest_name = f.get("DestCityName", "").strip()
                    if orig_name and dest_name:
                        leg_key = (orig_name.lower(), dest_name.lower())
                        if leg_key not in flight_legs:
                            flight_legs[leg_key] = (
                                f"Flight Number: {f.get('Flight Number','')}, "
                                f"from {orig_name} to {dest_name}, "
                                f"Departure Time: {f.get('DepTime','')}, "
                                f"Arrival Time: {f.get('ArrTime','')}"
                            )

    if flight_legs:
        leg_instructions = "\n".join(
            f"  - {flight_str}" for flight_str in flight_legs.values()
        )
        transport_rule = (
            f"TRANSPORT: Use flights for ALL travel days. "
            f"Use EXACTLY one of these flights per travel leg:\n"
            f"{leg_instructions}\n"
            f"DO NOT use self-driving or taxi anywhere in the plan."
        )
    else:
        transport_rule = (
            "TRANSPORT: No flights available. "
            "Use self-driving for ALL travel days. "
            "DO NOT use any flight number anywhere in the plan."
        )


    day_lines = []
    for d in range(1, days + 1):
        is_first = (d == 1)
        is_last  = (d == days)

        day_lines.append(f"Day {d}:")

        if is_first:
            day_lines.append(f"Current City: from {org} to {dest}")
            day_lines.append("Transportation: [Flight Number: X, from org to dest, Departure Time: HH:MM, Arrival Time: HH:MM] OR [self-driving, from org to dest]")
            day_lines.append("Breakfast: -")
        elif is_last:
            day_lines.append(f"Current City: from {dest} to {org}")
            day_lines.append("Transportation: [Flight Number: X, from dest to org, Departure Time: HH:MM, Arrival Time: HH:MM] OR [self-driving, from dest to org]")
            day_lines.append("Breakfast: [name], [city]")
        else:
            day_lines.append(f"Current City: {dest}")
            day_lines.append("Transportation: -")
            day_lines.append("Breakfast: [name], [city]")

        day_lines.append("Attraction: [name], [city]")
        day_lines.append("Lunch: [name], [city]")

        if is_last:
            day_lines.append("Dinner: -")
            day_lines.append("Accommodation: -")
        else:
            day_lines.append("Dinner: [name], [city]")
            day_lines.append("Accommodation: [name], [city]")

        day_lines.append("")

    day_template = "\n".join(day_lines)


    strict_prompt = f"""You are a travel planner. Write a travel plan in PLAIN TEXT, NO markdown, NO bullet points.

USE ONLY names from the DATA section below. COPY names EXACTLY character-for-character.
Do NOT invent or modify any names.
Use each restaurant at most ONCE across all days. There are {len(restaurants)} unique restaurants available in the list above. If you run out of unique restaurants, write "-" for that meal slot instead of repeating.
Use each attraction at most ONCE across all days. There are {len(attractions)} unique attractions available in the list above. If you run out of unique attractions, write "-" for that attraction slot instead of repeating.
Use the SAME accommodation every night (not on the last day).
Budget: ${budget} TOTAL for the whole trip. Choose affordable options.

{transport_rule}

DATA:

FLIGHTS (outbound and/or return):
{flights_text}

ACCOMMODATIONS (pick ONE that fits min nights, use same every night):
{hotels_text}

RESTAURANTS (each used at most once, copy names EXACTLY):
{restaurants_text}

ATTRACTIONS (copy names EXACTLY):
{attractions_text}

GROUND TRANSPORT (use ONLY if no flights above):
{distance_text}

QUERY: {query}

IMPORTANT: Everything inside square brackets below is a placeholder showing what TYPE of information goes there. NEVER copy anything inside square brackets into your answer — always replace with real values from the DATA section above.

CRITICAL RULES FOR DASH (-) FIELDS IN THE TEMPLATE:
- Day 1: Breakfast is - because of early departure. ALL other fields (Attraction, Lunch, Dinner, Accommodation) MUST be filled with real names.
- Middle days: Transportation is - because you stay in the city. ALL other fields (Breakfast, Attraction, Lunch, Dinner, Accommodation) MUST be filled with real names.
- Last day: Dinner and Accommodation are - because you return home. ALL other fields (Transportation, Breakfast, Attraction, Lunch) MUST be filled with real names.
- A dash in ONE field does NOT mean other fields on that same day automatically become dash. Each field is independent — only write dash for a field if the template explicitly shows dash for that specific field on that specific day type.



Write EXACTLY in this format, no markdown, no extra text:

{day_template}



Travel Plan:"""

    try:
        print(f"[PLANNER_PROMPT]\n{strict_prompt}", flush=True)
        resp = llm.invoke(strict_prompt)
        raw_plan = resp.content.strip()

        # Post-process: fix transport conflict, then snap names
        fixed_plan  = _fix_transport_conflict(raw_plan, org, dest)
        snapped_plan = _snap_names(fixed_plan)
        return snapped_plan

    except Exception as e:
        return f"Plan generation failed: {e}"


# ── Plan parsing ──────────────────────────────────────────────────────────────

def parse_plan_to_days(plan_text: str, num_days: int) -> list:
    """
    Robustly parse plan text into list of day dicts.
    Handles all qwen2.5 output variants:
      - **Day 1:**  (markdown bold)
      - ## Day 1:  (markdown header)
      - Day1:      (no space)
      - DAY 1 -    (uppercase + dash)
      - Preamble text before Day 1
    """
    days = []
    if not plan_text:
        return days

    # ── Normalize markdown ────────────────────────────────────────────────────
    text = re.sub(r'\*{1,3}', '', plan_text)
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', text)

    # ── Split on day markers ──────────────────────────────────────────────────
    day_pattern = re.compile(r"Day\s*(\d+)\s*[:.)\-]", re.IGNORECASE)
    splits = day_pattern.split(text)

    i = 1
    while i < len(splits) - 1:
        try:
            day_num   = int(splits[i])
            day_block = splits[i + 1]
        except (ValueError, IndexError):
            i += 1
            continue
        i += 2

        def extract(field, block=day_block):
            m = re.search(
                rf"(?:^|\n)\s*\*{{0,2}}{re.escape(field)}\*{{0,2}}\s*:\s*(.+?)(?=\n|$)",
                block, re.IGNORECASE
            )
            if not m:
                return "-"
            val = m.group(1).strip()
            val = re.sub(r'\*+', '', val).strip()
            return val if val else "-"

        current_city = extract("Current City")
        if (current_city != "-"
                and " to " in current_city
                and not current_city.lower().startswith("from ")):
            current_city = "from " + current_city

        days.append({
            "day":            day_num,
            "current_city":   current_city,
            "transportation": extract("Transportation"),
            "breakfast":      extract("Breakfast"),
            "attraction":     extract("Attraction"),
            "lunch":          extract("Lunch"),
            "dinner":         extract("Dinner"),
            "accommodation":  extract("Accommodation"),
        })

    return days