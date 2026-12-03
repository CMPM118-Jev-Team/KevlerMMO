"""Unit tests for MemoryStore observation/insight behavior."""

from memory_layer import MemoryConfig, MemoryStore
from memory_layer.embed import FakeEmbedder


def test_merge_identical_observations_inside_window():
	store = MemoryStore()
	assert store.add_observation("npc entered view", tick=1.0)
	assert store.add_observation("npc entered view", tick=5.0)
	assert len(store.observations) == 1
	assert store.observations[0].count == 2
	assert "(x2)" in store.observations[0].text


def test_unreflected_bundle_waits_until_full():
	store = MemoryStore(MemoryConfig(bundle_size=3))
	store.add_observation("a", tick=1)
	store.add_observation("b", tick=2)
	assert store.unreflected_bundle(3) == []
	store.add_observation("c", tick=3)
	bundle = store.unreflected_bundle(3)
	assert [rec.text for rec in bundle] == ["a", "b", "c"]


def test_mark_reflected_and_evict_prefers_reflected():
	store = MemoryStore(MemoryConfig(observation_cap=2))
	store.add_observation("old", tick=1)
	store.add_observation("mid", tick=2)
	store.mark_reflected([store.observations[0].id])
	assert store.add_observation("new", tick=3)
	texts = [rec.text for rec in store.observations]
	assert "old" not in texts
	assert "new" in texts


def test_add_insight_requires_embedding_and_ranks():
	store = MemoryStore()
	embedder = FakeEmbedder()
	assert not store.add_insight("food scarce north", tick=1, embedding=())
	vec = embedder.embed(["food scarce north"])[0]
	assert store.add_insight("food scarce north", tick=1, embedding=vec, importance=7)
	query = embedder.embed(["need food"])[0]
	picked = store.retrieve_insights(tick=10, query_embedding=query, limit=1)
	assert picked[0].text == "food scarce north"
	assert picked[0].last_access == 10
