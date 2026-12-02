#!/usr/bin/env python3
# ruff: noqa: E402
"""Feed synthetic observations and print a tagged state (no nmmo/network)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from memory_layer import AgentMemory, MemoryConfig
from memory_layer.embed import FakeEmbedder


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--recall", type=int, default=5)
	parser.add_argument("--bundle-size", type=int, default=3)
	args = parser.parse_args()

	mem = AgentMemory(
		config=MemoryConfig(bundle_size=args.bundle_size, top_k=args.recall),
		embedder=FakeEmbedder(),
		name="smoke-agent",
	)
	# Pretend insights already exist (no chat in smoke).
	texts = [
		"Food pressure is rising; prioritize rations",
		"Combat nearby; keep an escape tile",
		"Task needs more harvesting before exploring",
	]
	vectors = mem.embedder.embed(texts)
	for i, (text, emb) in enumerate(zip(texts, vectors, strict=True)):
		mem.store.add_insight(text, tick=i + 1, embedding=emb, importance=5 + i)

	state = {
		"tick": 10,
		"you": {"agent_id": 1, "health": 80, "food": 20, "water": 40, "gold": 1},
		"task": {"text": "Eat 3 food.", "progress": 0.0, "complete": False},
	}
	query = "need food and safety"
	out = mem.enrich(state, recall=args.recall, query_text=query)
	print(json.dumps(out, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
