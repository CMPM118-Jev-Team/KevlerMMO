"""Unit tests for MemoryStore observation/insight behavior."""

from memory_layer import FakeEmbedder, MemoryConfig, MemoryStore


def test_merge_identical_observations_inside_window():
	store = MemoryStore()
	assert store.add_observation("npc entered view", tick=1.0)
	assert store.add_observation("npc entered view", tick=5.0)
	assert len(store.observations) == 1
	assert store.observations[0].count == 2
	assert "(x2)" in store.observations[0].text


def test_merge_skips_reflected_and_unions_tags():
	store = MemoryStore()
	assert store.add_observation("npc appeared", tick=1.0, tags=("alpha",))
	obs_id = store.observations[0].id
	store.mark_reflected([obs_id])
	assert store.add_observation("npc appeared", tick=2.0, tags=("bravo",))
	assert len(store.observations) == 2
	assert store.observations[0].reflected
	assert not store.observations[1].reflected
	assert "bravo" in store.observations[1].tags

	store2 = MemoryStore()
	store2.add_observation("same event", tick=1.0, tags=("tagx",))
	store2.add_observation("same event", tick=2.0, tags=("tagy",))
	assert len(store2.observations) == 1
	assert "tagx" in store2.observations[0].tags
	assert "tagy" in store2.observations[0].tags


def test_unreflected_bundle_waits_until_full():
	store = MemoryStore(MemoryConfig(bundle_size=3))
	store.add_observation("a", tick=1)
	store.add_observation("b", tick=2)
	assert store.unreflected_bundle(3) == []
	store.add_observation("c", tick=3)
	bundle = store.unreflected_bundle(3)
	assert [rec.text for rec in bundle] == ["a", "b", "c"]


def test_recent_observations_returns_newest():
	store = MemoryStore()
	store.add_observation("a", tick=1)
	store.add_observation("b", tick=2)
	store.add_observation("c", tick=3)
	recent = store.recent_observations(2)
	assert [rec.text for rec in recent] == ["b", "c"]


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
