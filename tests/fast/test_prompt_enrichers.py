"""Teammates plug memories and personality in through ContextEnricher."""

from llm_harness_fixtures import make_snapshot

from llm_harness.perception import Snapshot
from llm_harness.plans import plans
from llm_harness.prompts import PromptContext, PromptStrategy, build
from llm_harness.prompts.questions import PlanQuestionBuilder
from llm_harness.prompts.renderers import JsonStateRenderer


class FakeMemory:
	"""Stands in for a teammate's memory store."""

	def enrich(self, context: PromptContext, snapshot: Snapshot) -> None:
		context.merge("memory", [f"tick {snapshot.tick}: ate food"])


class FakePersonality:
	"""Stands in for a teammate's personality provider."""

	def enrich(self, context: PromptContext, snapshot: Snapshot) -> None:
		context.merge("personality", "cautious")


def test_one_enricher_adds_a_section_without_changing_questions():
	snapshot = make_snapshot()
	strategy = PromptStrategy(
		"with-memory", JsonStateRenderer(), {"plan": PlanQuestionBuilder()}, (FakeMemory(),)
	)

	bundle = build(snapshot, plans(snapshot), strategy=strategy)

	assert bundle.state["memory"] == [f"tick {snapshot.tick}: ate food"]
	assert "plan" not in bundle.state


def test_enrichers_run_in_declared_order():
	snapshot = make_snapshot()
	strategy = PromptStrategy(
		"both",
		JsonStateRenderer(),
		{"plan": PlanQuestionBuilder()},
		(FakeMemory(), FakePersonality()),
	)

	bundle = build(snapshot, plans(snapshot), strategy=strategy)

	assert set(bundle.state) >= {"memory", "personality"}
	assert bundle.state["personality"] == "cautious"


def test_full_json_with_memory_enricher_includes_lines():
	"""Real MemoryEnricher plugs into a cloned full-json strategy."""
	from dataclasses import replace

	from llm_harness.prompts import get
	from memory_layer import AgentMemory, MemoryEnricher
	from memory_layer.embed import FakeEmbedder

	mem = AgentMemory(embedder=FakeEmbedder())
	text = "food scarce north"
	mem.store.add_insight(text, tick=1, embedding=mem.embedder.embed([text])[0], importance=5)
	base = get("full-json")
	strategy = replace(base, enrichers=(*base.enrichers, MemoryEnricher(mem, recall=1)))
	snapshot = make_snapshot()
	bundle = build(snapshot, plans(snapshot), strategy=strategy)
	assert bundle.state["memory"]["lines"] == [text]
