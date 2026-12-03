"""Opt-in observation → insight memory for System One state tagging.

Pure package: no llm_harness, nmmo, or torch imports. Feed observation strings,
optionally synthesize insights, then ``tag_state`` onto a state dict.

Public API:
	MemoryConfig: Caps and ranking knobs.
	MemoryStore: Per-agent dual store (observations + insights).
	tag_state: Attach retrieved insights onto a state dict (``recall=0`` omits).
	AgentMemory: Optional runtime used by play scripts.
	MemoryEnricher: Duck-typed ContextEnricher for prompt strategies.
"""

from memory_layer.config import MemoryConfig
from memory_layer.enricher import MemoryEnricher
from memory_layer.pipeline import AgentMemory
from memory_layer.store import MemoryStore
from memory_layer.tag import tag_state

__all__ = [
	"AgentMemory",
	"MemoryConfig",
	"MemoryEnricher",
	"MemoryStore",
	"tag_state",
]
