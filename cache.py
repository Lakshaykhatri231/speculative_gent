"""
cache.py — Speculative Actions-inspired tool result cache.

Way 1: EpisodeCache  — within a single task, cleared after each episode.
Way 3: PersistentCache — survives across all 50 tasks.

Both use key = (tool_name, normalized_args_string).
"""
import json
import os
from typing import Optional
from config import PERSISTENT_CACHE_PATH


class EpisodeCache:
    """
    Within-episode cache (Way 1).
    Prevents re-executing the same tool call when T needs the same result A already fetched.
    Cleared at the start of every new task.
    """

    def __init__(self):
        self._store: dict = {}
        self.hits  = 0
        self.total = 0

    @staticmethod
    def _key(tool_name: str, args: str) -> str:
        return f"{tool_name}||{args.strip()}"

    def get(self, tool_name: str, args: str) -> Optional[str]:
        self.total += 1
        val = self._store.get(self._key(tool_name, args))
        if val is not None:
            self.hits += 1
        return val

    def set(self, tool_name: str, args: str, result: str):
        self._store[self._key(tool_name, args)] = result

    def reset(self):
        self._store.clear()
        self.hits  = 0
        self.total = 0


class PersistentCache:
    """
    Cross-episode cache (Way 3).
    TravelPlanner queries often involve the same cities/dates.
    e.g. FlightSearch[Norfolk, 2022-03-10] may appear in multiple episodes.
    This eliminates ALL duplicate tool calls across the entire experiment.
    Saved to disk so it survives between experiment runs.
    """

    def __init__(self, path: str = PERSISTENT_CACHE_PATH):
        self.path   = path
        self._store: dict = {}
        self.hits   = 0
        self.total  = 0
        self._load()

    @staticmethod
    def _key(tool_name: str, args: str) -> str:
        return f"{tool_name}||{args.strip()}"

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r") as f:
                    self._store = json.load(f)
            except Exception:
                self._store = {}

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self._store, f)

    def get(self, tool_name: str, args: str) -> Optional[str]:
        self.total += 1
        val = self._store.get(self._key(tool_name, args))
        if val is not None:
            self.hits += 1
        return val

    def set(self, tool_name: str, args: str, result: str):
        self._store[self._key(tool_name, args)] = result
        self._save()   # persist every write


# ── Global singletons shared across all nodes ────────────────────────────────
episode_cache    = EpisodeCache()
persistent_cache = PersistentCache()
