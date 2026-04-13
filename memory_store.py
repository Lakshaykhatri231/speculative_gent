"""
memory_store.py — Episode memory + Sherlock-inspired risk estimation.

Instead of a pre-trained DistilBERT classifier (DSP), we derive risk from
our own episode history: risk(tool) = rollbacks / total_speculations.

This memory serves dual purpose:
  1. Risk profile for Sherlock risk-aware ordering
  2. Organic improvement — accuracy increases with each episode
"""
import json
import os
from typing import Dict, List
from config import MEMORY_STORE_PATH

# Tools known to TravelPlanner
KNOWN_TOOLS = [
    "FlightSearch", "AccommodationSearch", "RestaurantSearch",
    "AttractionSearch", "GoogleDistanceMatrix", "CitySearch",
    "NotebookWrite", "Planner"
]

DEFAULT_RISK = 0.3   # unknown tool → medium risk (be cautious)


class MemoryStore:
    """
    Stores cumulative rollback counts per tool type.
    After each episode, update() is called with the episode's tool-level stats.
    get_risk_profile() returns current risk estimates used by risk.py.
    """

    def __init__(self, path: str = MEMORY_STORE_PATH):
        self.path = path
        self.rollback_counts: Dict[str, Dict[str, int]] = {
            t: {"rollbacks": 0, "total": 0} for t in KNOWN_TOOLS
        }
        self.episodes: List[Dict] = []
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r") as f:
                    data = json.load(f)
                    self.rollback_counts = data.get("rollback_counts", self.rollback_counts)
                    self.episodes        = data.get("episodes", [])
            except Exception:
                pass

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump({
                "rollback_counts": self.rollback_counts,
                "episodes": self.episodes[-100:]   # keep last 100
            }, f, indent=2)

    def get_risk_profile(self) -> Dict[str, float]:
        """
        Returns risk score per tool (0 = always correct, 1 = always wrong).
        Used by Sherlock risk-aware ordering in risk.py.
        First episode: all 0.5 (unknown).
        After N episodes: calibrated from actual rollback rates.
        """
        profile = {}
        for tool in KNOWN_TOOLS:
            # Planner is never verified by T — Gate 2 in commit_rollback handles it
            if tool == "Planner":
                profile[tool] = 0.0
                continue
            counts = self.rollback_counts.get(tool, {"rollbacks": 0, "total": 0})
            if counts["total"] == 0:
                profile[tool] = DEFAULT_RISK
            else:
                profile[tool] = counts["rollbacks"] / counts["total"]
        return profile

    def update(self, episode_data: Dict):
        """
        Called at end of each episode by memory_update_node.

        episode_data format:
        {
            "query_idx": int,
            "tool_stats": {
                "FlightSearch": {"rollbacks": 1, "total": 3},
                "AccommodationSearch": {"rollbacks": 0, "total": 2},
                ...
            },
            "total_time": float,
            "constraint_score": float,
            "rollback_count": int,
            "speculation_hits": int,
            "speculation_total": int,
            "cache_hits": int,
            "cache_total": int
        }
        """
        for tool, counts in episode_data.get("tool_stats", {}).items():
            if tool not in self.rollback_counts:
                self.rollback_counts[tool] = {"rollbacks": 0, "total": 0}
            self.rollback_counts[tool]["rollbacks"] += counts.get("rollbacks", 0)
            self.rollback_counts[tool]["total"]     += counts.get("total", 0)

        self.episodes.append(episode_data)
        self._save()


# ── Global singleton ──────────────────────────────────────────────────────────
memory_store = MemoryStore()
