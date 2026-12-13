#!/usr/bin/env python3
# ruff: noqa: E402
"""Minimal AgentMemory smoke: seed insights and print budgeted recall lines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from memory_layer import AgentMemory, FakeEmbedder, MemoryConfig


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
	texts = [
		"Food pressure rising; prioritize rations [3t ago]",
		"Combat nearby; keep escape tile [1t ago]",
		"Task needs more harvesting before exploring [8t ago]",
	]
	vectors = mem.embedder.embed(texts)
	for i, (text, emb) in enumerate(zip(texts, vectors, strict=True)):
		mem.store.add_insight(text, tick=i + 1, embedding=emb, importance=5 + i)

	lines = mem.recall_lines(tick=10, recall=args.recall, query_text="need food and safety")
	print(json.dumps({"memory": {"lines": lines}}, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
