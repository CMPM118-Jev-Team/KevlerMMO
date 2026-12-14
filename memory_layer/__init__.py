"""Opt-in observation → insight memory for System One / System 2.

Pure package: no llm_harness, nmmo, or torch imports. Inject ``ChatClient`` /
``Embedder`` from outside (e.g. ``chat_clients``).

Public API:
	MemoryConfig, MemoryStore: dual observation/insight store.
	AgentMemory: ingest, non-blocking synthesis, planner seams.
	MemoryEnricher: duck-typed ContextEnricher for prompt strategies.
"""

from memory_layer.agent import AgentMemory, MemoryDebugLog, MemoryEnricher
from memory_layer.protocols import FakeEmbedder, UsageTotals, add_usage, estimate_usd
from memory_layer.store import MemoryConfig, MemoryStore

__all__ = [
	"AgentMemory",
	"FakeEmbedder",
	"MemoryConfig",
	"MemoryDebugLog",
	"MemoryEnricher",
	"MemoryStore",
	"UsageTotals",
	"add_usage",
	"estimate_usd",
]
