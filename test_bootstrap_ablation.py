"""
test_bootstrap_ablation.py — Compare bootstrap vs. raw LLM cold-start on step 1.

Usage:
    python test_bootstrap_ablation.py                  # runs all 50 queries
    python test_bootstrap_ablation.py --n 10           # first 10 queries
    python test_bootstrap_ablation.py --query_idx 3 7  # specific queries

What it tests:
    For each query, runs BOTH modes side-by-side without touching any state:
      [A] Bootstrap  — the current hardcoded _bootstrap_actions output
      [B] Raw LLM    — approximation_llm asked cold (empty scratchpad, step_n=1)

    Then scores each predicted action set on 5 criteria:
      1. flight_present    — at least one FlightSearch action
      2. hotel_present     — at least one AccommodationSearch action
      3. restaurant_present— at least one RestaurantSearch action
      4. city_correct      — org/dest appear in args (no hallucinated city)
      5. date_present      — date string appears in FlightSearch args
      6. no_planner_early  — Planner not called on step 1 (too early)
      7. no_notebook_early — NotebookWrite not the first action (nothing to write yet)

    Prints a per-query table and a summary comparison.
"""

import os
import sys
import re
import argparse
import json

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# Try to locate project root automatically if run from outputs/
for candidate in [ROOT, os.path.join(ROOT, ".."), os.path.expanduser("~/Desktop/SpeculatingAgent")]:
    if os.path.exists(os.path.join(candidate, "config.py")):
        sys.path.insert(0, candidate)
        ROOT = candidate
        break

from config import K_STEPS, QUERIES_DB_DIR
from llm_clients import approximation_llm, _count_tokens

# ── Load validation queries ───────────────────────────────────────────────────
import csv

VALIDATION_CSV = os.path.join(QUERIES_DB_DIR, "validation.csv")

def load_queries(n: int = 50, indices: list = None) -> list:
    rows = []
    with open(VALIDATION_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if indices is not None:
                if i in indices:
                    rows.append((i, row))
            else:
                rows.append((i, row))
                if len(rows) >= n:
                    break
    return rows


# ── Bootstrap logic (copied verbatim from approximation_node) ─────────────────
def _bootstrap_actions(org: str, dest: str, dates: list, k: int) -> list:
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


# ── Raw LLM cold-start ────────────────────────────────────────────────────────
COLD_PROMPT = """You are a travel planning agent.

Travel query: {query}
Origin city (spell EXACTLY as shown): {org}
Destination city (spell EXACTLY as shown): {dest}
Trip dates: {dates}

Steps taken so far (0 steps, 0 notebook entries):
(no steps yet)

⚠️ DO NOT call Planner yet — only 0/6 entries. Search more first.

Predict the next {k} tool actions. Use the EXACT city spellings above.

Available tools:
FlightSearch[Departure City, Destination City, YYYY-MM-DD]
AccommodationSearch[City]
RestaurantSearch[City]
AttractionSearch[City]
GoogleDistanceMatrix[City, City, self-driving|taxi]
NotebookWrite[Short description]
Planner[Full query]

Output exactly {k} lines in this format:
Action 1: ToolName[args]
Action 2: ToolName[args]"""


def parse_k_actions(text: str, k: int) -> list:
    lines = text.strip().split("\n")
    actions = []
    pattern = re.compile(r"^Action\s*\d+\s*[:.)]\s*(.+)$", re.IGNORECASE)
    for line in lines:
        m = pattern.match(line.strip())
        if m:
            action = m.group(1).strip()
            actions.append(action)
        if len(actions) == k:
            break
    return actions


def llm_cold_start(query: str, org: str, dest: str, dates: list) -> tuple:
    """Returns (actions_list, raw_response_text, token_count)."""
    dates_str = ", ".join(dates[:2]) if dates else "2022-03-10"
    prompt = COLD_PROMPT.format(
        query=query[:300], org=org, dest=dest,
        dates=dates_str, k=K_STEPS
    )
    try:
        resp = approximation_llm.invoke(prompt)
        tokens = _count_tokens(resp)
        actions = parse_k_actions(resp.content, K_STEPS)
        return actions, resp.content, tokens
    except Exception as e:
        return [], str(e), 0


# ── Scoring ───────────────────────────────────────────────────────────────────
def score_actions(actions: list, org: str, dest: str, dates: list) -> dict:
    """Score a list of predicted actions on 7 criteria. Each is 0 or 1."""
    joined = " ".join(actions).lower()
    date_str = dates[0].lower() if dates else ""

    def tool_present(name):
        return int(any(a.lower().startswith(name.lower()) for a in actions))

    flight_present     = tool_present("FlightSearch")
    hotel_present      = tool_present("AccommodationSearch")
    restaurant_present = tool_present("RestaurantSearch")
    no_planner_early   = int(not any(a.lower().startswith("planner") for a in actions))
    no_notebook_early  = int(not (actions and actions[0].lower().startswith("notebookwrite")))

    # City correctness: org and dest appear in args of at least one action
    city_correct = int(
        org.lower() in joined and dest.lower() in joined
    )

    # Date in a FlightSearch arg
    date_present = 0
    for a in actions:
        if a.lower().startswith("flightsearch") and date_str and date_str in a.lower():
            date_present = 1
            break
        if a.lower().startswith("flightsearch") and re.search(r"\d{4}-\d{2}-\d{2}", a):
            date_present = 1
            break

    total = (flight_present + hotel_present + restaurant_present +
             city_correct + date_present + no_planner_early + no_notebook_early)

    return {
        "flight_present":     flight_present,
        "hotel_present":      hotel_present,
        "restaurant_present": restaurant_present,
        "city_correct":       city_correct,
        "date_present":       date_present,
        "no_planner_early":   no_planner_early,
        "no_notebook_early":  no_notebook_early,
        "total":              total,
        "max":                7,
    }


SCORE_KEYS = [
    "flight_present", "hotel_present", "restaurant_present",
    "city_correct", "date_present", "no_planner_early", "no_notebook_early"
]

# ── Pretty printing ───────────────────────────────────────────────────────────
def _tick(v): return "✓" if v else "✗"
def _bar(n, m, w=20):
    filled = int(w * n / m) if m > 0 else 0
    return "█" * filled + "░" * (w - filled)


def print_query_result(idx, query_row, boot_scores, llm_scores,
                       boot_actions, llm_actions, llm_raw, verbose):
    org   = query_row.get("org", "?")
    dest  = query_row.get("dest", "?")
    query = query_row.get("query", "?")[:80]

    print(f"\n{'─'*72}")
    print(f"  Q{idx:02d} | {org} → {dest} | \"{query}\"")
    print(f"{'─'*72}")

    bt = boot_scores["total"]
    lt = llm_scores["total"]
    winner = "TIE" if bt == lt else ("BOOTSTRAP" if bt > lt else "LLM")
    print(f"  Score  Bootstrap={bt}/7   LLM={lt}/7   Winner={winner}")
    print()

    header = f"  {'Criterion':<22} {'Bootstrap':>10}   {'LLM':>10}"
    print(header)
    print(f"  {'─'*22} {'─'*10}   {'─'*10}")
    for k in SCORE_KEYS:
        b = boot_scores[k]
        l = llm_scores[k]
        diff = ""
        if b != l:
            diff = "  ← DIFF"
        print(f"  {k:<22} {_tick(b):>10}   {_tick(l):>10}{diff}")

    if verbose:
        print()
        print("  Bootstrap actions:")
        for i, a in enumerate(boot_actions, 1):
            print(f"    {i}. {a}")
        print()
        print("  LLM actions:")
        for i, a in enumerate(llm_actions, 1):
            print(f"    {i}. {a}")
        if not llm_actions:
            print(f"    (none parsed — raw output below)")
            for line in llm_raw.strip().split("\n")[:8]:
                print(f"    | {line}")


def print_summary(results: list):
    n = len(results)
    if n == 0:
        print("No results.")
        return

    print(f"\n{'═'*72}")
    print(f"  ABLATION SUMMARY  ({n} queries)")
    print(f"{'═'*72}")

    boot_totals = {k: 0 for k in SCORE_KEYS}
    llm_totals  = {k: 0 for k in SCORE_KEYS}
    boot_wins = llm_wins = ties = 0

    for r in results:
        bs = r["boot_scores"]
        ls = r["llm_scores"]
        for k in SCORE_KEYS:
            boot_totals[k] += bs[k]
            llm_totals[k]  += ls[k]
        if bs["total"] > ls["total"]:
            boot_wins += 1
        elif ls["total"] > bs["total"]:
            llm_wins += 1
        else:
            ties += 1

    print(f"\n  {'Criterion':<22} {'Bootstrap %':>12} {'LLM %':>10}  {'Better':>10}")
    print(f"  {'─'*22} {'─'*12} {'─'*10}  {'─'*10}")
    for k in SCORE_KEYS:
        bp = boot_totals[k] / n * 100
        lp = llm_totals[k]  / n * 100
        better = "→ EQUAL" if bp == lp else ("→ BOOTSTRAP" if bp > lp else "→ LLM")
        bar_b = _bar(int(bp), 100, 8)
        bar_l = _bar(int(lp), 100, 8)
        print(f"  {k:<22} {bp:>5.1f}% {bar_b}  {lp:>5.1f}% {bar_l}  {better}")

    avg_boot = sum(r["boot_scores"]["total"] for r in results) / n
    avg_llm  = sum(r["llm_scores"]["total"]  for r in results) / n

    print(f"\n  Avg total score    Bootstrap={avg_boot:.2f}/7   LLM={avg_llm:.2f}/7")
    print(f"  Win counts         Bootstrap={boot_wins}   LLM={llm_wins}   Ties={ties}")
    print()

    avg_tokens = sum(r["llm_tokens"] for r in results) / n
    print(f"  Avg LLM tokens/query for cold start: {avg_tokens:.0f}")
    print(f"  Bootstrap tokens/query:               0  (hardcoded, zero inference)")

    # Recommendation
    print(f"\n{'─'*72}")
    if avg_boot >= avg_llm + 0.5:
        print("  VERDICT: Bootstrap wins clearly — hardcoded first actions are more")
        print("  reliable than the LLM cold-starting from nothing. Keep it.")
    elif avg_llm >= avg_boot + 0.5:
        print("  VERDICT: LLM cold-start is competitive — you could remove bootstrap,")
        print("  but you'd spend tokens on inference that's currently free.")
    else:
        print("  VERDICT: Near-tie. Bootstrap costs 0 tokens and is deterministic.")
        print("  The LLM cold-start brings no meaningful gain — keep the bootstrap.")
    print(f"{'═'*72}\n")


# ── Query parsing helpers ─────────────────────────────────────────────────────
def _parse_dates(row: dict) -> list:
    """Extract date list from CSV row. Handles both 'date' and separate fields."""
    raw = row.get("date", row.get("dates", ""))
    if isinstance(raw, str) and raw.strip():
        # Could be JSON list or comma-separated
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
        return [d.strip() for d in raw.split(",") if d.strip()]
    # Try separate start/end columns
    start = row.get("departure_date", row.get("start_date", ""))
    end   = row.get("return_date",    row.get("end_date",   ""))
    if start:
        return [start, end] if end else [start]
    return ["2022-03-10"]


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Bootstrap ablation test")
    parser.add_argument("--n",         type=int,   default=50,
                        help="Number of queries to test (default: 50)")
    parser.add_argument("--query_idx", type=int,   nargs="+",
                        help="Specific query indices to test, e.g. --query_idx 0 3 7")
    parser.add_argument("--verbose",   action="store_true",
                        help="Print all predicted actions per query")
    parser.add_argument("--save",      type=str,   default="",
                        help="Save results JSON to this path, e.g. --save ablation.json")
    args = parser.parse_args()

    indices = args.query_idx if args.query_idx else None
    n       = len(indices) if indices else args.n

    print(f"\nLoading queries from {VALIDATION_CSV} ...")
    rows = load_queries(n=n, indices=indices)
    print(f"Loaded {len(rows)} queries. K_STEPS={K_STEPS}\n")

    results = []

    for query_idx, row in rows:
        org   = row.get("org",  row.get("departure", "")).strip()
        dest  = row.get("dest", row.get("destination", "")).strip()
        query = row.get("query", "").strip()
        dates = _parse_dates(row)

        if not org or not dest or not query:
            print(f"  Q{query_idx:02d}: skipping — missing org/dest/query in CSV row")
            continue

        # ── Bootstrap ──────────────────────────────────────────────────────────
        boot_actions = _bootstrap_actions(org, dest, dates, K_STEPS)
        boot_scores  = score_actions(boot_actions, org, dest, dates)

        # ── LLM cold-start ────────────────────────────────────────────────────
        print(f"  Q{query_idx:02d}: calling LLM cold-start ({org} → {dest}) ...", end=" ", flush=True)
        llm_actions, llm_raw, llm_tokens = llm_cold_start(query, org, dest, dates)
        llm_scores = score_actions(llm_actions, org, dest, dates)
        print(f"done ({llm_tokens} tokens, {len(llm_actions)} actions parsed)")

        result = {
            "query_idx":    query_idx,
            "org":          org,
            "dest":         dest,
            "query":        query[:120],
            "boot_actions": boot_actions,
            "llm_actions":  llm_actions,
            "boot_scores":  boot_scores,
            "llm_scores":   llm_scores,
            "llm_tokens":   llm_tokens,
        }
        results.append(result)

        print_query_result(query_idx, row, boot_scores, llm_scores,
                           boot_actions, llm_actions, llm_raw, args.verbose)

    print_summary(results)

    if args.save:
        with open(args.save, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.save}\n")


if __name__ == "__main__":
    main()