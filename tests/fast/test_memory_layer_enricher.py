"""Tests for MemoryEnricher (duck-typed ContextEnricher)."""

from memory_layer import AgentMemory, MemoryEnricher
from memory_layer.embed import FakeEmbedder


class FakeContext:
	"""Minimal PromptContext stand-in (no llm_harness import)."""

	def __init__(self, facts: dict) -> None:
		self.facts = facts

	def merge(self, section: str, value) -> None:
		self.facts[section] = value


def _memory_with_insights(*texts: str) -> AgentMemory:
	mem = AgentMemory(embedder=FakeEmbedder())
	for i, text in enumerate(texts):
		emb = mem.embedder.embed([text])[0]
		mem.store.add_insight(text, tick=i + 1, embedding=emb, importance=5)
	return mem


def test_memory_enricher_merges_lines():
	mem = _memory_with_insights("food scarce north", "monster nearby")
	context = FakeContext(
		{
			"tick": 9,
			"you": {"health": 80, "food": 20, "water": 50},
			"task": {"text": "survive"},
		}
	)
	MemoryEnricher(mem, recall=2).enrich(context)

	assert "memory" in context.facts
	assert set(context.facts["memory"]) == {"lines"}
	assert len(context.facts["memory"]["lines"]) == 2


def test_memory_enricher_recall_zero_is_noop():
	mem = _memory_with_insights("food scarce north")
	facts = {"tick": 1, "you": {}, "task": {}}
	context = FakeContext(dict(facts))
	MemoryEnricher(mem, recall=0).enrich(context)
	assert context.facts == facts


def test_memory_enricher_includes_decisions():
	mem = _memory_with_insights("ate food")
	mem.decisions = ["tick 1: drink -> +0.10"]
	context = FakeContext(
		{"tick": 2, "you": {"health": 50, "food": 40, "water": 10}, "task": {"text": "x"}}
	)
	MemoryEnricher(mem, recall=1, decision_recall=1).enrich(context)
	assert context.facts["memory"]["decisions"] == ["tick 1: drink -> +0.10"]
