"""Tests for tag_state enrichment."""

from memory_layer import MemoryStore, tag_state
from memory_layer.embed import FakeEmbedder


def test_recall_zero_omits_memory_key():
	store = MemoryStore()
	state = {"tick": 3, "you": {"agent_id": 1}}
	out = tag_state(state, store, recall=0)
	assert "memory" not in out
	assert out["tick"] == 3


def test_tag_state_adds_ranked_lines():
	store = MemoryStore()
	embedder = FakeEmbedder()
	texts = ["food scarce north", "monster nearby"]
	for i, text in enumerate(texts):
		store.add_insight(text, tick=i + 1, embedding=embedder.embed([text])[0], importance=5)
	state = {"tick": 9}
	query = embedder.embed(["need food"])[0]
	out = tag_state(state, store, recall=2, query_embedding=query)
	assert "memory" in out
	assert set(out["memory"]) == {"lines"}
	assert len(out["memory"]["lines"]) == 2
	assert all(isinstance(line, str) and line for line in out["memory"]["lines"])
