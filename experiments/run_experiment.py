"""
experiments/run_experiment.py — Runs both agents on N_QUERIES tasks.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import time
import argparse
import pandas as pd
from tqdm import tqdm

from config import (
    N_QUERIES, QUERIES_DB_DIR,
    SPECULATIVE_PLANS_PATH, BASELINE_PLANS_PATH,
    METRICS_PATH, OUTPUT_DIR
)
from cache import episode_cache


def load_queries(n: int = N_QUERIES):
    csv_path   = os.path.join(QUERIES_DB_DIR, "validation.csv")
    jsonl_path = os.path.join(QUERIES_DB_DIR, "validation_ref_info.jsonl")

    df   = pd.read_csv(csv_path)
    rows = df.head(n).to_dict(orient="records")

    ref_infos = []
    if os.path.exists(jsonl_path):
        with open(jsonl_path, "r") as f:
            for line in f.read().strip().split("\n"):
                try:
                    ref_infos.append(json.loads(line))
                except Exception:
                    ref_infos.append({})
    else:
        ref_infos = [{} for _ in rows]

    queries = []
    for i, row in enumerate(rows):
        ref = ref_infos[i] if i < len(ref_infos) else {}

        # Parse local_constraint
        lc = row.get("local_constraint", "{}")
        if isinstance(lc, str):
            try:
                lc = json.loads(lc.replace("'", '"'))
            except Exception:
                lc = {}
        if not isinstance(lc, dict):
            lc = {}
        lc.setdefault("house rule",     None)
        lc.setdefault("cuisine",        None)
        lc.setdefault("room type",      None)
        lc.setdefault("transportation", None)
        row["local_constraint"] = lc

        # Parse date
        date_field = row.get("date", "[]")
        if isinstance(date_field, str):
            try:
                date_field = json.loads(date_field.replace("'", '"'))
            except Exception:
                date_field = []
        row["date"] = date_field

        queries.append({
            "query_data": row,
            "ref_info":   json.dumps(ref) if ref else "",
            "idx":        i,
        })

    print(f"Loaded {len(queries)} queries.")
    return queries


def run_speculative(queries: list) -> list:
    from graph import build_graph
    from config import K_STEPS
    from tools_wrapper import set_query_context

    graph   = build_graph()
    results = []

    for item in tqdm(queries, desc="Speculative Agent"):
        qd  = item["query_data"]
        idx = item["idx"]

        episode_cache.reset()
        set_query_context(idx)

        initial_state = {
            "query":      qd.get("query", ""),
            "query_idx":  idx,
            "ref_info":   item["ref_info"],
            "days":       int(qd.get("days", 3)),
            "org":        qd.get("org", ""),
            "dest":       qd.get("dest", ""),
            "visiting_city_number": int(qd.get("visiting_city_number", 1)),
            "date":                 qd.get("date", []),
            "people_number":        int(qd.get("people_number", 1)),
            "local_constraint":     qd.get("local_constraint", {
                "house rule": None, "cuisine": None,
                "room type":  None, "transportation": None,
            }),
            "budget": int(qd.get("budget", 999999)),
            "level":  qd.get("level", "easy"),
            "scratchpad":       "",
            "step_n":           1,
            "notebook_content": "{}",
            "k":                    K_STEPS,
            "speculated_steps":     [],
            "executed_results":     [],
            "risk_ordered_indices": [],
            "verified_mask":     [],
            "first_failure_idx": -1,
            "rollback_flag":     False,
            "checkpoint_scratchpad": "",
            "checkpoint_step_n":     1,
            "checkpoint_notebook":   "{}",
            "risk_profile": {},
            "finished":         False,
            "final_plan_text":  "",
            "plan_structured":  [],
            "start_time":        time.time(),
            "step_times":        [],
            "token_count_A":     0,
            "token_count_T":     0,
            "rollback_count":    0,
            "speculation_hits":  0,
            "speculation_total": 0,
            "cache_hits":        0,
            "cache_total":       0,
            # Must pre-declare — LangGraph drops evaluator results otherwise
            "commonsense_score": 0.0,
            "hard_score":        0.0,
            "final_pass":        False,
            "total_time":        0.0,
        }

        print(f"[INIT_STATE] query_idx={idx}, rollback_flag={initial_state.get('rollback_flag', 'KEY MISSING')}", flush=True)
        print(f"[INIT_STATE] all keys with rollback in name: { {k:v for k,v in initial_state.items() if 'rollback' in k} }", flush=True)

        try:
            final_state = graph.invoke(initial_state, {"recursion_limit": 200})
            result = {
                "idx":                idx,
                "query":              qd.get("query", ""),
                "plan":               final_state.get("plan_structured", []),
                "final_plan_text":    final_state.get("final_plan_text", ""),
                "commonsense_score":  final_state.get("commonsense_score", 0.0),
                "hard_score":         final_state.get("hard_score", 0.0),
                "final_pass":         final_state.get("final_pass", False),
                "total_time":         final_state.get("total_time", 0.0),
                "avg_step_time": (
                    sum(final_state.get("step_times", [1])) /
                    max(len(final_state.get("step_times", [1])), 1)
                ),
                "steps_taken":        final_state.get("step_n", 0),
                "tokens_A":           final_state.get("token_count_A", 0),
                "tokens_T":           final_state.get("token_count_T", 0),
                "total_tokens": (
                    final_state.get("token_count_A", 0) +
                    final_state.get("token_count_T", 0)
                ),
                "rollback_count":     final_state.get("rollback_count", 0),
                "speculation_hits":   final_state.get("speculation_hits", 0),
                "speculation_total":  final_state.get("speculation_total", 0),
                "cache_hits":         final_state.get("cache_hits", 0),
                "cache_total":        final_state.get("cache_total", 0),
            }
        except Exception as e:
            print(f"[speculative] Task {idx} failed: {e}")
            result = {
                "idx": idx, "query": qd.get("query", ""),
                "plan": [], "final_plan_text": "",
                "commonsense_score": 0.0, "hard_score": 0.0, "final_pass": False,
                "total_time": 0.0, "avg_step_time": 0.0, "steps_taken": 0,
                "tokens_A": 0, "tokens_T": 0, "total_tokens": 0,
                "rollback_count": 0, "speculation_hits": 0,
                "speculation_total": 0, "cache_hits": 0, "cache_total": 0,
                "error": str(e),
            }

        results.append(result)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(SPECULATIVE_PLANS_PATH, "a") as f:
            f.write(json.dumps(result) + "\n")

    return results


def run_baseline(queries: list) -> list:
    from baseline.sequential_react import run_sequential_react
    from nodes.evaluator_node import evaluator_node

    results = []

    for item in tqdm(queries, desc="Baseline (Sequential ReAct)"):
        qd  = item["query_data"]
        idx = item["idx"]

        try:
            # Pass idx so set_query_context uses correct ref_info
            res = run_sequential_react(qd.get("query", ""), qd, idx)

            dummy_state = {
                "plan_structured":      res.get("plan", []),
                "org":                  qd.get("org", ""),
                "dest":                 qd.get("dest", ""),
                "days":                 int(qd.get("days", 3)),
                "visiting_city_number": int(qd.get("visiting_city_number", 1)),
                "date":                 qd.get("date", []),
                "people_number":        int(qd.get("people_number", 1)),
                "local_constraint":     qd.get("local_constraint", {
                    "house rule": None, "cuisine": None,
                    "room type": None, "transportation": None,
                }),
                "budget":               int(qd.get("budget", 999999)),
                "level":                qd.get("level", "easy"),
                "query_idx":            idx,
                "start_time":           time.time() - res.get("total_time", 0),
            }
            eval_res = evaluator_node(dummy_state)

            result = {
                "idx":               idx,
                "query":             qd.get("query", ""),
                "plan":              res.get("plan", []),
                "final_plan_text":   res.get("final_plan_text", ""),
                "commonsense_score": eval_res.get("commonsense_score", 0.0),
                "hard_score":        eval_res.get("hard_score", 0.0),
                "final_pass":        eval_res.get("final_pass", False),
                "total_time":        res.get("total_time", 0.0),
                "avg_step_time":     res.get("avg_step_time", 0.0),
                "steps_taken":       res.get("steps_taken", 0),
                "tokens_A":          0,
                "tokens_T":          res.get("total_tokens", 0),
                "total_tokens":      res.get("total_tokens", 0),
            }
        except Exception as e:
            print(f"[baseline] Task {idx} failed: {e}")
            result = {
                "idx": idx, "query": qd.get("query", ""),
                "plan": [], "final_plan_text": "",
                "commonsense_score": 0.0, "hard_score": 0.0, "final_pass": False,
                "total_time": 0.0, "avg_step_time": 0.0, "steps_taken": 0,
                "tokens_A": 0, "tokens_T": 0, "total_tokens": 0,
                "error": str(e),
            }

        results.append(result)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(BASELINE_PLANS_PATH, "a") as f:
            f.write(json.dumps(result) + "\n")

    return results


def aggregate(results: list, label: str) -> dict:
    if not results:
        return {}

    def mean(key):
        vals = [r[key] for r in results if key in r and r[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    def pct(key):
        return round(mean(key) * 100, 2)

    agg = {
        "label":                 label,
        "n_tasks":               len(results),
        "commonsense_score_pct": pct("commonsense_score"),
        "hard_score_pct":        pct("hard_score"),
        "final_pass_rate_pct":   pct("final_pass"),
        "avg_total_time_sec":    mean("total_time"),
        "avg_step_time_sec":     mean("avg_step_time"),
        "avg_steps_taken":       mean("steps_taken"),
        "avg_total_tokens":      mean("total_tokens"),
    }

    if results and "speculation_hits" in results[0]:
        spec_total  = sum(r.get("speculation_total", 0) for r in results)
        spec_hits   = sum(r.get("speculation_hits",  0) for r in results)
        cache_total = sum(r.get("cache_total",  0) for r in results)
        cache_hits  = sum(r.get("cache_hits",   0) for r in results)
        rb          = sum(r.get("rollback_count", 0) for r in results)
        agg["speculation_hit_rate_pct"] = (
            round(spec_hits / spec_total * 100, 2) if spec_total else 0.0
        )
        agg["cache_hit_rate_pct"] = (
            round(cache_hits / cache_total * 100, 2) if cache_total else 0.0
        )
        agg["total_rollbacks"]        = rb
        agg["avg_rollbacks_per_task"] = round(rb / len(results), 2)

    return agg


def save_metrics(spec_results, base_results):
    spec_agg = aggregate(spec_results, "Speculative Agent")
    base_agg = aggregate(base_results, "Sequential Baseline")
    metrics  = {"speculative": spec_agg, "baseline": base_agg}
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["speculative", "baseline", "both"], default="both")
    parser.add_argument("--n_queries", type=int, default=N_QUERIES)
    args = parser.parse_args()

    queries      = load_queries(args.n_queries)
    spec_results = []
    base_results = []

    if args.mode in ("speculative", "both"):
        print("\n=== Running Speculative Agent ===")
        spec_results = run_speculative(queries)

    if args.mode in ("baseline", "both"):
        print("\n=== Running Sequential Baseline ===")
        base_results = run_baseline(queries)

    if args.mode == "speculative" and os.path.exists(BASELINE_PLANS_PATH):
        base_results = [json.loads(l) for l in
                        open(BASELINE_PLANS_PATH).read().strip().split("\n") if l]
    if args.mode == "baseline" and os.path.exists(SPECULATIVE_PLANS_PATH):
        spec_results = [json.loads(l) for l in
                        open(SPECULATIVE_PLANS_PATH).read().strip().split("\n") if l]

    if spec_results or base_results:
        save_metrics(spec_results, base_results)
        from results.show_results import print_results_table
        print_results_table(METRICS_PATH)