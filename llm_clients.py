"""
llm_clients.py — Ollama LLM instances used across all nodes.
Both models must be pulled before running:
  ollama pull qwen2.5:3b
  ollama pull qwen2.5:7b-instruct-q4_K_M
"""
from langchain_ollama import ChatOllama
from config import APPROXIMATION_MODEL, TARGET_MODEL


def _count_tokens(response) -> int:
    """Extract token count from Ollama response metadata if available."""
    meta = getattr(response, "response_metadata", {})
    gen  = meta.get("eval_count", 0)          # tokens generated
    prmp = meta.get("prompt_eval_count", 0)   # tokens in prompt
    if gen or prmp:
        return gen + prmp
    # Fallback: rough character estimate
    return len(response.content) // 4


# ── Approximation agent (small, fast) ─────────────────────────────────────────
approximation_llm = ChatOllama(
    model=APPROXIMATION_MODEL,
    temperature=0.1,   # slightly creative for diverse action predictions
    num_predict=512,   # actions are short
    num_ctx=4096,
)

# ── Target agent (large, strong) ──────────────────────────────────────────────
target_llm = ChatOllama(
    model=TARGET_MODEL,
    temperature=0.0,   # deterministic for verification + plan generation
    num_predict=2048,  # plan generation needs more tokens
    num_ctx=8192,      # longer context for full trajectory
)
