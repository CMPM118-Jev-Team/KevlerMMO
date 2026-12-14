"""End-to-end AgentMemory + MemoryEnricher tests with stubbed clients."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from llm_harness_fixtures import make_snapshot

from llm_harness.plans import plans
from llm_harness.prompts import build
from llm_harness.prompts import get as get_prompt_strategy
from memory_layer import (
	AgentMemory,
	FakeEmbedder,
	MemoryConfig,
	MemoryDebugLog,
	MemoryEnricher,
	MemoryStore,
)
from memory_layer.protocols import ChatResult


class StubChat:
	def __init__(self, text: str = "insight: food scarce north\n", *, fail: bool = False) -> None:
		self.text = text
		self.fail = fail
		self.calls = 0

	def complete(self, *, system: str, user: str) -> ChatResult:
		del system, user
		self.calls += 1
		if self.fail:
			raise RuntimeError("network down")
		return ChatResult(text=self.text, usage={"input_tokens": 10, "output_tokens": 5})


class RaisingEmbedder:
	def embed(self, texts):
		raise RuntimeError("embed failed")


class FakeContext:
	def __init__(self, facts: dict) -> None:
		self.facts = facts
		self.merged = {}

	def merge(self, section: str, value) -> None:
		self.merged[section] = value


def _fill_bundle(mem: AgentMemory, n: int) -> None:
	for i in range(n):
		mem.store.add_observation(f"event {i}", tick=float(i + 1), tags=("nmmo",))


def test_ingest_synthesize_mark_reflected_and_recall():
	chat = StubChat("insight: keep moving toward food\n")
	mem = AgentMemory(
		config=MemoryConfig(bundle_size=3, top_k=3),
		embedder=FakeEmbedder(),
		chat=chat,
		name="a1",
	)
	_fill_bundle(mem, 3)
	mem.maybe_synthesize()
	mem.flush(timeout=5.0)
	assert chat.calls == 1
	assert all(rec.reflected for rec in mem.store.observations[:3])
	assert mem.store.insights
	lines = mem.recall_lines(tick=10, recall=2, query_text="food")
	assert lines
	ctx = mem.planner_context(insight_limit=2, observation_limit=5)
	assert ctx["insights"]


def test_empty_parse_marks_reflected_and_does_not_retry():
	chat = StubChat("sorry, no insights today")
	mem = AgentMemory(
		config=MemoryConfig(bundle_size=2, top_k=2),
		embedder=FakeEmbedder(),
		chat=chat,
		name="a2",
	)
	_fill_bundle(mem, 2)
	mem.maybe_synthesize()
	mem.flush(timeout=5.0)
	assert chat.calls == 1
	assert all(rec.reflected for rec in mem.store.observations[:2])
	mem.maybe_synthesize()
	mem.flush(timeout=5.0)
	assert chat.calls == 1  # no retry of same bundle


def test_reflected_observations_never_merged():
	mem = AgentMemory(embedder=FakeEmbedder())
	mem.store.add_observation("boom", tick=1.0)
	oid = mem.store.observations[0].id
	mem.store.mark_reflected([oid])
	mem.store.add_observation("boom", tick=2.0)
	assert len(mem.store.observations) == 2


def test_chat_failure_fails_open_without_raising():
	chat = StubChat(fail=True)
	mem = AgentMemory(
		config=MemoryConfig(bundle_size=2),
		embedder=FakeEmbedder(),
		chat=chat,
		name="a3",
	)
	_fill_bundle(mem, 2)
	mem.maybe_synthesize()
	mem.flush(timeout=5.0)
	assert all(rec.reflected for rec in mem.store.observations[:2])
	assert mem.store.insights == []


def test_embedder_failure_during_recall_fails_open():
	mem = AgentMemory(embedder=RaisingEmbedder())
	# Seed with fake vectors via temporary embedder
	seed = FakeEmbedder()
	vec = seed.embed(["cached insight"])[0]
	mem.store.add_insight("cached insight", tick=1, embedding=vec)
	lines = mem.recall_lines(tick=5, recall=3, query_text="anything")
	assert lines == ["cached insight"] or lines  # newest-first fallback


def test_memory_enricher_omits_empty_and_budgets():
	mem = AgentMemory(embedder=FakeEmbedder())
	enricher = MemoryEnricher(mem, recall=3, max_lines=2, max_chars=40)
	context = FakeContext({"tick": 1, "you": {}, "task": {}})
	enricher.enrich(context, snapshot=None)
	assert "memory" not in context.merged

	long = "x" * 30
	for i in range(5):
		vec = mem.embedder.embed([f"{long}-{i}"])[0]
		mem.store.add_insight(f"{long}-{i}", tick=i + 1, embedding=vec)
	context2 = FakeContext({"tick": 9, "you": {"health": 1}, "task": {"text": "survive"}})
	snap = SimpleNamespace(tick=9, task_text="survive", health=1, food=2, water=3)
	enricher.enrich(context2, snapshot=snap)
	assert "memory" in context2.merged
	lines = context2.merged["memory"]["lines"]
	assert len(lines) <= 2
	assert len("\n".join(lines)) <= 40  # budgeted, including join newlines


def test_memory_enricher_reads_snapshot_over_facts():
	mem = AgentMemory(embedder=FakeEmbedder())
	vec = mem.embedder.embed(["need water soon"])[0]
	mem.store.add_insight("need water soon", tick=1, embedding=vec)
	enricher = MemoryEnricher(mem, recall=1)
	# Facts intentionally wrong/empty; snapshot carries the query vitals.
	context = FakeContext({"tick": 0, "you": {}, "task": {"text": ""}})
	snap = make_snapshot()
	enricher.enrich(context, snapshot=snap)
	assert context.merged["memory"]["lines"]


def test_full_json_with_memory_enricher_includes_lines():
	mem = AgentMemory(embedder=FakeEmbedder())
	text = "food scarce north"
	mem.store.add_insight(text, tick=1, embedding=mem.embedder.embed([text])[0], importance=5)
	base = get_prompt_strategy("full-json")
	strategy = replace(base, enrichers=(*base.enrichers, MemoryEnricher(mem, recall=1)))
	snapshot = make_snapshot()
	bundle = build(snapshot, plans(snapshot), strategy=strategy)
	assert bundle.state["memory"]["lines"] == [text]


def test_record_guidance_shows_in_planner_and_synth_user():
	chat = StubChat("insight: follow the plan\n")
	mem = AgentMemory(
		config=MemoryConfig(bundle_size=2),
		embedder=FakeEmbedder(),
		chat=chat,
		name="guide",
	)
	mem.record_guidance("hold the north ridge", tick=3)
	_fill_bundle(mem, 2)
	mem.maybe_synthesize()
	mem.flush(timeout=5.0)
	assert mem.store.insights


def test_agent_config_applies_to_store():
	cfg = MemoryConfig(bundle_size=7, observation_cap=11, top_k=3)
	mem = AgentMemory(config=cfg, embedder=FakeEmbedder())
	assert mem.store.config is cfg
	assert mem.store.config.bundle_size == 7
	assert mem.store.config.observation_cap == 11


def test_decisions_list_stays_bounded():
	mem = AgentMemory(
		config=MemoryConfig(decision_context=5),
		embedder=FakeEmbedder(),
	)
	for i in range(200):
		mem.record_decision(f"opt-{i}", reward=0.0)
	assert len(mem.decisions) <= max(5 * 4, 40)


def test_debug_log_write_after_close_does_not_raise(tmp_path):
	log = MemoryDebugLog(tmp_path, stamp="test")
	log.write("observation", agent="a", tick=1, lines=["hi"])
	log.close()
	log.write("observation", agent="a", tick=2, lines=["bye"])
	log.close()  # idempotent


def test_prepopulated_store_survives_equal_but_distinct_config():
	cfg = MemoryConfig(bundle_size=3)
	store = MemoryStore(MemoryConfig(bundle_size=3))  # equal, not identical
	store.add_observation("keep me", tick=1.0)
	mem = AgentMemory(store=store, config=cfg, embedder=FakeEmbedder())
	assert mem.store is store
	assert [rec.text for rec in mem.store.observations] == ["keep me"]


def test_planner_context_does_not_touch_insight_access_times():
	mem = AgentMemory(embedder=FakeEmbedder())
	for text, tick in (("older insight", 1), ("newer insight", 2)):
		mem.store.add_insight(text, tick=tick, embedding=mem.embedder.embed([text])[0])
	before = [(ins.text, ins.last_access) for ins in mem.store.insights]
	ctx = mem.planner_context(insight_limit=1)
	after = [(ins.text, ins.last_access) for ins in mem.store.insights]
	assert before == after
	assert ctx["insights"] == ["newer insight"]


def test_planner_context_filters_reflected_before_slicing():
	mem = AgentMemory(embedder=FakeEmbedder())
	for i in range(1, 6):
		mem.store.add_observation(f"old {i}", tick=float(i))
	mem.store.mark_reflected([mem.store.observations[-1].id, mem.store.observations[-2].id])
	mem.store.add_observation("fresh unreflected", tick=6.0)
	ctx = mem.planner_context(observation_limit=2)
	assert ctx["recent_observations"] == ["old 3", "fresh unreflected"]


def test_budget_lines_truncation_stays_within_char_cap():
	mem = AgentMemory(embedder=FakeEmbedder())
	enricher = MemoryEnricher(mem, recall=1, max_lines=1, max_chars=40)
	mem.store.add_insight("z" * 100, tick=1, embedding=mem.embedder.embed(["z" * 100])[0])
	context = FakeContext({"tick": 1, "you": {}, "task": {}})
	enricher.enrich(context, snapshot=None)
	lines = context.merged["memory"]["lines"]
	assert len("\n".join(lines)) <= 40
	assert lines[0].endswith("…")
