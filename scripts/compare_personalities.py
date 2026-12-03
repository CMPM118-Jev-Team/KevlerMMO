#!/usr/bin/env python3
"""Compare personality x style combinations on a combat task.

Runs each (personality, style) pair on the same map and task, logging per-tick
results so plan divergence can be measured. The task is ``ScoreHit(N=5)`` which
requires landing 5 hits on NPCs — aggressive personalities should choose attack
plans, cautious ones should flee or forage.

    python scripts/compare_personalities.py
    python scripts/compare_personalities.py --agents 8 --ticks 100  # harder
"""

# ruff: noqa: E402
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from nmmo.task import base_predicates as bp
from nmmo.task.task_spec import TaskSpec

from llm_harness.actions import fallback
from llm_harness.adapter import snapshot
from llm_harness.env import make_env, record_replay, save_replay
from llm_harness.policy import Decision, SystemOnePolicy
from llm_harness.prompts.personalities import (
	Personalities,
	PersonalityStyle,
	make_enricher,
)
from llm_harness.systemone import SystemOneClient, SystemOneError

PERSONALITIES = ["cautious", "greedy", "altruist", "loner", "aggressive", "researcher", "farmer"]
STYLES = ["instruction", "roleplay"]

COMBAT_TASK = TaskSpec(eval_fn=bp.CountEvent, eval_fn_kwargs={"event": "SCORE_HIT", "N": 5})
COMBAT_TASK_TEXT = "Land 5 hits on any creature in combat."

CONFIG_PATH = REPO_ROOT / "config" / "personalities.json"


def safe_act(policy, snap) -> Decision:
	try:
		return policy.act(snap)
	except (SystemOneError, OSError, TimeoutError) as exc:
		return Decision(action=fallback(snap.options), source="error", error=str(exc))


def percentile(values, fraction):
	if not values:
		return 0.0
	ordered = sorted(values)
	return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]


def run_one(
	personality: str,
	style: str,
	agents: int,
	ticks: int,
	seed: int,
	model: str,
	retries: int,
	concurrency: int,
	input_price: float,
) -> dict:
	"""Run one episode and return summary stats + per-tick log path."""
	env = make_env(agents, ticks, seed=seed)
	# Patch make_tasks to use the combat task
	obs, _info = env.reset(
		seed=seed,
		map_id=7,
		make_task_fn=lambda: _make_tasks_with(env, COMBAT_TASK),
	)

	try:
		client = SystemOneClient(model=model, max_retries=retries)
	except SystemOneError as exc:
		print(f"error: {exc}", file=sys.stderr)
		return {}

	personalities = Personalities.from_file(CONFIG_PATH)
	ps = PersonalityStyle(style)
	enricher = make_enricher(personalities, personality, ps)

	policy = SystemOnePolicy(
		client,
		prompt_strategy="full-json",
		decision_strategy="plan",
		enrichers=(enricher,),
	)

	time.strftime("%Y%m%dT%H%M%S", time.gmtime())
	log_path = REPO_ROOT / "runs" / "comparison2" / f"{personality}_{style}.jsonl"
	log_path.parent.mkdir(parents=True, exist_ok=True)
	out = log_path.open("w")

	replay = record_replay(env)

	sources = {}
	input_tokens = 0
	output_tokens = 0
	latencies = []
	total_reward = 0.0
	deaths = 0
	truncations = 0
	ticks_done = 0

	with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool, out:
		for _tick in range(ticks):
			alive = list(env.agents)
			if not alive:
				break

			snaps = [snapshot(env, aid, obs, task_text=COMBAT_TASK_TEXT) for aid in alive]
			decisions = list(pool.map(lambda snap: safe_act(policy, snap), snaps))
			actions = {aid: decision.action for aid, decision in zip(alive, decisions, strict=True)}

			obs, rewards, terminated, truncated, _info = env.step(actions)
			ticks_done += 1

			for aid, decision in zip(alive, decisions, strict=True):
				response = decision.response
				sources[decision.source] = sources.get(decision.source, 0) + 1
				if response is not None:
					input_tokens += response.input_tokens
					output_tokens += response.output_tokens
					latencies.append(response.latency_ms)
				total_reward += rewards.get(aid, 0.0)
				deaths += int(bool(terminated.get(aid)))
				truncations += int(bool(truncated.get(aid)))
				out.write(
					json.dumps(
						{
							"tick": ticks_done,
							"agent": int(aid),
							"source": decision.source,
							"plan": decision.plan_id,
							"trigger": decision.trigger,
							"action": decision.action,
							"confidence": decision.confidence,
							"model": response.model if response else None,
							"input_tokens": response.input_tokens if response else 0,
							"output_tokens": response.output_tokens if response else 0,
							"latency_ms": round(response.latency_ms, 1) if response else None,
							"reward": round(float(rewards.get(aid, 0.0)), 4),
							"terminated": bool(terminated.get(aid)),
							"error": decision.error,
							"decision_strategy": decision.decision_strategy,
						}
					)
					+ "\n"
				)

	calls = sources.get("model", 0)
	cost = input_tokens / 1_000_000 * input_price

	summary = {
		"personality": personality,
		"style": style,
		"ticks": ticks_done,
		"agents_alive": len(env.agents),
		"deaths": deaths,
		"truncations": truncations,
		"total_reward": round(total_reward, 4),
		"calls": calls,
		"input_tokens": input_tokens,
		"output_tokens": output_tokens,
		"cost": round(cost, 6),
		"latency_p50": round(median(latencies), 1) if latencies else 0,
		"latency_p95": round(percentile(latencies, 0.95), 1) if latencies else 0,
		"latency_max": round(max(latencies), 1) if latencies else 0,
		"log_file": str(log_path),
	}

	save_replay(replay, log_path.with_suffix(""))

	print(
		f"  {personality}/{style}: {ticks_done} ticks, reward {total_reward:.2f}, "
		f"calls {calls}, deaths {deaths}, cost ${cost:.4f}"
	)
	return summary


def _make_tasks_with(env, task: TaskSpec):
	from nmmo.task.task_spec import make_task_from_spec

	return make_task_from_spec(env.possible_agents, [task] * len(env.possible_agents))


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--agents", type=int, default=8)
	parser.add_argument("--ticks", type=int, default=100)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--model", default="jev-latest")
	parser.add_argument("--retries", type=int, default=3)
	parser.add_argument("--concurrency", type=int, default=8)
	parser.add_argument("--input-price-per-million", type=float, default=0.042)
	parser.add_argument("--personalities", nargs="*", default=PERSONALITIES)
	parser.add_argument("--styles", nargs="*", default=STYLES)
	args = parser.parse_args()

	print(f"Task: {COMBAT_TASK_TEXT}")
	print(f"Config: {args.agents} agents, {args.ticks} ticks, seed {args.seed}")
	print(
		f"Runs: {len(args.personalities)} personalities x {len(args.styles)} styles = "
		f"{len(args.personalities) * len(args.styles)} runs"
	)
	print()

	results = []
	for p in args.personalities:
		for s in args.styles:
			result = run_one(
				p,
				s,
				args.agents,
				args.ticks,
				args.seed,
				args.model,
				args.retries,
				args.concurrency,
				args.input_price_per_million,
			)
			if result:
				results.append(result)

	summary_path = REPO_ROOT / "runs" / "comparison2" / "summary.csv"
	with summary_path.open("w") as f:
		f.write(
			"personality,style,ticks,agents_alive,deaths,truncations,total_reward,"
			"calls,input_tokens,output_tokens,cost,latency_p50,latency_p95,latency_max\n"
		)
		for r in results:
			f.write(
				f"{r['personality']},{r['style']},{r['ticks']},{r['agents_alive']},"
				f"{r['deaths']},{r['truncations']},{r['total_reward']},"
				f"{r['calls']},{r['input_tokens']},{r['output_tokens']},{r['cost']},"
				f"{r['latency_p50']},{r['latency_p95']},{r['latency_max']}\n"
			)

	total_cost = sum(r["cost"] for r in results)
	print(f"\n=== ALL {len(results)} RUNS COMPLETE ===")
	print(f"Total cost: ${total_cost:.4f}")
	print(f"Summary: {summary_path}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
