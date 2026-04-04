"""
config.py — All paths and constants for the SpeculatingAgent project.
Place this file alongside your TravelPlanner/ folder.
"""
import os

# ── Directory roots ──────────────────────────────────────────────────────────
BASE_DIR           = os.path.dirname(os.path.abspath(__file__))
TRAVELPLANNER_DIR  = os.path.join(BASE_DIR, "TravelPlanner")
DATABASE_DIR       = os.path.join(TRAVELPLANNER_DIR, "database")
QUERIES_DB_DIR     = os.path.join(TRAVELPLANNER_DIR, "queries_db")
EVALUATION_DIR     = os.path.join(TRAVELPLANNER_DIR, "evaluation")

# ── Tool database paths (NOT NEEDED — ref_info.jsonl used instead) ───────────
# All tool data is pre-fetched in queries_db/validation_ref_info.jsonl
# No CSV files required.

# ── Query data paths ──────────────────────────────────────────────────────────
VALIDATION_CSV_PATH      = os.path.join(QUERIES_DB_DIR, "validation.csv")
VALIDATION_REF_INFO_PATH = os.path.join(QUERIES_DB_DIR, "validation_ref_info.jsonl")

# ── Ollama model names ────────────────────────────────────────────────────────
APPROXIMATION_MODEL = "qwen2.5:3b"                  # fast, small — predicts steps
TARGET_MODEL        = "qwen2.5:7b-instruct-q4_K_M"  # strong — verifies steps

# ── Agent hyper-parameters ────────────────────────────────────────────────────
K_STEPS        = 4    # fixed number of speculation steps (no DSP dynamic k)
MAX_STEPS      = 30    # max total steps before forcing plan generation
RISK_THRESHOLD = 0.4   # above this → synchronous verification (Sherlock)
MIN_CATEGORIES_FILLED = 5

# ── Experiment settings ───────────────────────────────────────────────────────
N_QUERIES = 50  # number of validation queries to run

# ── Output paths ──────────────────────────────────────────────────────────────
OUTPUT_DIR              = os.path.join(BASE_DIR, "outputs")
SPECULATIVE_PLANS_PATH  = os.path.join(OUTPUT_DIR, "speculative_plans.jsonl")
BASELINE_PLANS_PATH     = os.path.join(OUTPUT_DIR, "baseline_plans.jsonl")
METRICS_PATH            = os.path.join(OUTPUT_DIR, "metrics.json")
MEMORY_STORE_PATH       = os.path.join(OUTPUT_DIR, "memory_store.json")
PERSISTENT_CACHE_PATH   = os.path.join(OUTPUT_DIR, "persistent_cache.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)