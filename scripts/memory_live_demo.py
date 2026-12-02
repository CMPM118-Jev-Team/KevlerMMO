#!/usr/bin/env python3
# ruff: noqa: E402
"""Live demo: NMMO observations → Haiku insights → Ollama embeddings → tagged state.

Prints the exact system/user prompts used for insight synthesis, the model
reply, stored insights, and a sample tagged state after retrieval.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from llm_harness.actions import fallback
from llm_harness.adapter import snapshot
from llm_harness.env import make_env, make_tasks
from llm_harness.perception import to_state
from memory_layer import AgentMemory, MemoryConfig
from memory_layer.backend import ChatBackend, HttpEmbedder
from memory_layer.debug_log import MemoryDebugLog
from memory_layer.synthesize import (
	insight_system_prompt,
	insight_user_prompt,
	parse_insights,
)


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--agents", type=int, default=4)
	p.add_argument("--ticks", type=int, default=40)
	p.add_argument("--bundle-size", type=int, default=12)
	p.add_argument("--recall", type=int, default=5)
	p.add_argument("--seed", type=int, default=1)
	p.add_argument("--map-id", type=int, default=7)
	p.add_argument("--agent-id", type=int, default=1, help="which agent to print in detail")
	p.add_argument("--chat-adapter", choices=["anthropic", "openai"], default="anthropic")
	p.add_argument("--embed-url", default="http://localhost:11434/v1/embeddings")
	p.add_argument("--embed-model", default="nomic-embed-text")
	p.add_argument(
		"--memory-debug",
		action="store_true",
		default=True,
		help="write obs/insight prompts under runs/memory-<stamp>/ (default on)",
	)
	p.add_argument("--no-memory-debug", action="store_true")
	return p.parse_args()


def synthesize_verbose(mem: AgentMemory, chat: ChatBackend) -> list[str]:
	"""Run one insight job and print prompts + reply."""
	bundle = mem.store.unreflected_bundle(mem.config.bundle_size)
	if not bundle:
		return []
	obs_texts = [rec.text for rec in bundle]
	source_ids = [rec.id for rec in bundle]
	prior = [ins.text for ins in mem.store.insights[-mem.config.insight_context :]]
	system = insight_system_prompt()
	user = insight_user_prompt(
		name=mem.name,
		observations=obs_texts,
		prior_insights=prior,
		recent_decisions=mem.decisions[-mem.config.decision_context :],
	)
	print("\n" + "=" * 72)
	print(f"INSIGHT JOB for {mem.name}  (bundle={len(obs_texts)} observations)")
	print("=" * 72)
	print("\n--- SYSTEM PROMPT ---\n")
	print(system)
	print("\n--- USER PROMPT ---\n")
	print(user)
	result = chat.complete(system=system, user=user)
	print("\n--- RAW MODEL REPLY ---\n")
	print(result.text)
	print("\n--- USAGE ---")
	print(json.dumps(result.usage, indent=2))
	parsed = parse_insights(result.text)
	texts = [row["text"] for row in parsed]
	print("\n--- PARSED INSIGHTS ---")
	for i, text in enumerate(texts, 1):
		print(f"  {i}. {text}")
	vectors = mem.embedder.embed(texts)
	print("\n--- EMBEDDINGS ---")
	print(f"  model vectors: {len(vectors)} x {len(vectors[0]) if vectors else 0} dims (Ollama)")
	tick = float(bundle[-1].t)
	for text, emb in zip(texts, vectors, strict=True):
		mem.store.add_insight(
			text,
			tick=tick,
			embedding=emb,
			source_ids=source_ids,
			importance=mem.config.default_importance,
		)
	mem.store.mark_reflected(source_ids)
	return texts


def main() -> int:
	args = parse_args()
	chat = ChatBackend(adapter=args.chat_adapter)
	embedder = HttpEmbedder(url=args.embed_url, model=args.embed_model)
	# Smoke the embedder once up front
	probe = embedder.embed(["probe"])
	print(f"Ollama embed OK: dims={len(probe[0])} model={args.embed_model}")

	cfg = MemoryConfig(bundle_size=args.bundle_size, top_k=args.recall)
	memory_debug = None
	if args.memory_debug and not args.no_memory_debug:
		memory_debug = MemoryDebugLog(REPO_ROOT)
		print(f"memory debug: {memory_debug.path}", flush=True)
	env = make_env(args.agents, args.ticks, seed=args.seed)
	obs, _ = env.reset(seed=args.seed, map_id=args.map_id, make_task_fn=lambda: make_tasks(env))

	memories: dict[int, AgentMemory] = {}
	focus = args.agent_id
	printed_obs = 0

	for _ in range(args.ticks):
		alive = list(env.agents)
		if not alive:
			break
		actions = {}
		for agent_id in alive:
			snap = snapshot(env, agent_id, obs, task_text="Eat 3 food.")
			state = to_state(snap)
			mem = memories.setdefault(
				int(agent_id),
				AgentMemory(
					config=cfg,
					embedder=embedder,
					chat=chat,
					name=f"agent-{agent_id}",
					debug_log=memory_debug,
				),
			)
			lines = mem.ingest_state(state)
			if int(agent_id) == focus and lines:
				for line in lines:
					print(f"[obs agent {agent_id} t={state.get('tick')}] {line}")
					printed_obs += 1
			# Try to synthesize as soon as a bundle is ready
			if mem.store.pending_unreflected_count() >= cfg.bundle_size:
				if int(agent_id) == focus or not any(m.store.insights for m in memories.values()):
					synthesize_verbose(mem, chat)
				else:
					mem.maybe_synthesize()
			mem.record_decision("move:stay", 0.0)
			actions[agent_id] = fallback(snap.options)
		obs, *_ = env.step(actions)
		# Stop after focus agent has at least one insight
		focus_mem = memories.get(focus)
		if focus_mem and focus_mem.store.insights:
			break

	focus_mem = memories.get(focus)
	if focus_mem is None:
		print("focus agent never spawned", file=sys.stderr)
		return 1
	if not focus_mem.store.insights:
		print(
			f"No insights yet for agent {focus}: "
			f"{focus_mem.store.pending_unreflected_count()} pending obs "
			f"(need {cfg.bundle_size}). Try --ticks higher or --bundle-size lower.",
			file=sys.stderr,
		)
		return 2

	# Show retrieval into state
	state = focus_mem.previous_state or {"tick": 0}
	you = state.get("you") or {}
	task = state.get("task") or {}
	query = (
		f"task {task.get('text')} hp={you.get('health')} "
		f"food={you.get('food')} water={you.get('water')}"
	)
	tagged = focus_mem.enrich(state, recall=args.recall, query_text=query)
	print("\n" + "=" * 72)
	print("TAGGED STATE memory block (real Ollama retrieval)")
	print("=" * 72)
	print(json.dumps(tagged.get("memory"), indent=2))
	print(f"\nquery used for retrieval:\n  {query}")
	print(f"observations printed for focus agent: {printed_obs}")
	print(f"total insights stored: {len(focus_mem.store.insights)}")
	if memory_debug is not None:
		# Snapshot final stores for inspection
		for agent_id, mem in memories.items():
			(memory_debug.dir / f"agent-{agent_id}-observations.json").write_text(
				__import__("json").dumps(
					[
						{"id": r.id, "text": r.text, "tick": r.t, "reflected": r.reflected}
						for r in mem.store.observations
					],
					indent=2,
				)
				+ "\n",
				encoding="utf-8",
			)
			(memory_debug.dir / f"agent-{agent_id}-insights.json").write_text(
				__import__("json").dumps(
					[
						{
							"id": r.id,
							"text": r.text,
							"tick": r.t,
							"importance": r.importance,
							"source_ids": list(r.source_ids),
						}
						for r in mem.store.insights
					],
					indent=2,
				)
				+ "\n",
				encoding="utf-8",
			)
		memory_debug.close()
		print(f"memory debug: {memory_debug.path}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
