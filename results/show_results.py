"""
results/show_results.py — Reads metrics.json and prints the full results
table comparing your speculative agent against the sequential baseline.

Usage:
    python results/show_results.py
    python results/show_results.py --metrics_path outputs/metrics.json
"""
import json
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import METRICS_PATH


def delta(spec_val, base_val, higher_is_better=True):
    """Return a formatted Δ string with direction arrow."""
    if base_val == 0:
        return "  N/A "
    diff = spec_val - base_val
    pct  = diff / base_val * 100 if base_val != 0 else 0
    arrow = "↑" if (diff > 0) == higher_is_better else "↓"
    sign  = "+" if diff >= 0 else ""
    return f"{arrow} {sign}{pct:.1f}%"


def print_results_table(metrics_path: str = METRICS_PATH):
    if not os.path.exists(metrics_path):
        print(f"No metrics file found at {metrics_path}. Run the experiment first.")
        return

    with open(metrics_path) as f:
        m = json.load(f)

    spec = m.get("speculative", {})
    base = m.get("baseline",    {})

    W = 72   # table width

    def row(label, spec_key, base_key=None, unit="",
            higher_is_better=True, spec_only=False):
        bk = base_key or spec_key
        sv = spec.get(spec_key, 0.0)
        bv = base.get(bk, 0.0) if not spec_only else None

        sv_str = f"{sv:.2f}{unit}"
        bv_str = f"{bv:.2f}{unit}" if bv is not None else "  N/A"
        if spec_only:
            dv_str = "(novel metric)"
        else:
            dv_str = delta(sv, bv, higher_is_better)

        print(f"  {label:<42} {bv_str:>8}   {sv_str:>8}   {dv_str:>12}")

    print()
    print("=" * W)
    print("  RESULTS ON TRAVELPLANNER VALIDATION SET "
          f"({spec.get('n_tasks', '?')} tasks)")
    print("=" * W)
    print(f"  {'Metric':<42} {'Baseline':>8}   {'Ours':>8}   {'Change':>12}")
    print("-" * W)

    print("  ACCURACY")
    row("Commonsense Constraint Score (%)",
        "commonsense_score_pct", higher_is_better=True, unit="%")
    row("Hard Constraint Score (%)",
        "hard_score_pct",        higher_is_better=True, unit="%")
    row("Final Pass Rate (%)",
        "final_pass_rate_pct",   higher_is_better=True, unit="%")

    print("-" * W)
    print("  SPEED")
    row("Avg Total Time / Task (sec)",
        "avg_total_time_sec",    higher_is_better=False, unit="s")
    row("Avg Stepwise Time / Step (sec)",
        "avg_step_time_sec",     higher_is_better=False, unit="s")
    row("Avg Steps Taken / Task",
        "avg_steps_taken",       higher_is_better=False)

    print("-" * W)
    print("  COST (tokens)")
    row("Avg Total Tokens / Task",
        "avg_total_tokens",      higher_is_better=False)

    print("-" * W)
    print("  NOVEL METRICS (Speculative Agent only)")
    row("Speculation Hit Rate (%)",
        "speculation_hit_rate_pct",
        spec_only=True, unit="%", higher_is_better=True)
    row("Cache Hit Rate (%)",
        "cache_hit_rate_pct",
        spec_only=True, unit="%", higher_is_better=True)
    row("Total Rollbacks",
        "total_rollbacks",
        spec_only=True, higher_is_better=False)
    row("Avg Rollbacks / Task",
        "avg_rollbacks_per_task",
        spec_only=True, higher_is_better=False)

    print("=" * W)
    print()

    # Narrative summary
    if base and spec:
        st = spec.get("avg_total_time_sec", 0)
        bt = base.get("avg_total_time_sec", 0)
        if bt > 0:
            speedup = (bt - st) / bt * 100
            direction = "faster" if speedup > 0 else "slower"
            print(f"  Time reduction : {abs(speedup):.1f}% {direction} than baseline")

        sc = spec.get("avg_total_tokens", 0)
        bc = base.get("avg_total_tokens", 0)
        if bc > 0:
            cost_delta = (sc - bc) / bc * 100
            direction = "more" if cost_delta > 0 else "fewer"
            print(f"  Token overhead : {abs(cost_delta):.1f}% {direction} tokens than baseline")

        print(f"  Speculation hit: {spec.get('speculation_hit_rate_pct', 0):.1f}% "
              f"of speculated steps were correct")
        print(f"  Cache savings  : {spec.get('cache_hit_rate_pct', 0):.1f}% "
              f"of tool calls served from cache")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_path", type=str, default=METRICS_PATH)
    args = parser.parse_args()
    print_results_table(args.metrics_path)
