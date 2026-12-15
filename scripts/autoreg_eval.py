#!/usr/bin/env python3
"""Score one prompt strategy and decision setting on a fixed task set.

Every agent in an episode gets the same task. An episode reports how many agents
completed it, their mean task progress, deaths, model calls and tokens, plus the
last model decisions of agents that failed, which the optimizer reads.

    python scripts/autoreg_eval.py --dry-run
    python scripts/autoreg_eval.py --instructions runs/autoreg/best.txt --seeds 1 2 3

Unlike ``play_systemone.py``, the state carries the real ``task.progress``.
"""

# ruff: noqa: E402  (the repo root must be on sys.path before first-party imports)
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from nmmo.systems import item, skill
from nmmo.task import base_predicates as bp
from nmmo.task.task_spec import TaskSpec

from llm_harness.actions import fallback
from llm_harness.adapter import snapshot
from llm_harness.env import make_env, make_tasks
from llm_harness.policy import INTERVAL, Decision, SystemOnePolicy
from llm_harness.prompts.autoreg import score, tuned_strategy
from llm_harness.systemone import DEFAULT_MODEL, SystemOneClient, SystemOneError


def _spec(fn, **kwargs) -> TaskSpec:
	return TaskSpec(eval_fn=fn, eval_fn_kwargs=kwargs)


def _count(event: str, n: int) -> TaskSpec:
	return _spec(bp.CountEvent, event=event, N=n)


def _skill(name, level: int) -> TaskSpec:
	return _spec(bp.AttainSkill, skill=name, level=level, num_agent=1)


# task id -> (spec, task.text). TRAIN is shown to the optimizer; HOLDOUT never is.
TRAIN = {
	"eat_3": (_count("EAT_FOOD", 3), "Eat 3 food."),
	"drink_3": (_count("DRINK_WATER", 3), "Drink water 3 times."),
	"harvest_2": (
		_count("HARVEST_ITEM", 2),
		"Harvest 2 items from fish, herbs, ore, trees or crystal.",
	),
	"hit_3": (_count("SCORE_HIT", 3), "Land 3 hits on any creature in combat."),
	"fishing_2": (_skill(skill.Fishing, 2), "Reach fishing level 2."),
}
HOLDOUT = {
	"herbalism_2": (_skill(skill.Herbalism, 2), "Reach herbalism level 2."),
	"eat_ration": (_spec(bp.ConsumeItem, item=item.Ration, level=0, quantity=1), "Eat 1 ration."),
}
TASKS = {**TRAIN, **HOLDOUT}
TRACE_LEN = 3  # model decisions kept per failed agent


def safe_act(policy: SystemOnePolicy, snap) -> Decision:
	"""One agent's decision; an API failure becomes a logged fallback."""
	try:
		return policy.act(snap)
	except SystemOneError as exc:
		return Decision(action=fallback(snap.options), source="error", error=str(exc))


def run_episode(
	client,
	task_id: str,
	seed: int,
	*,
	prompt_strategy="full-json",
	decision_strategy: str = "plan",
	interval: int = INTERVAL,
	agents: int = 8,
	ticks: int = 100,
	map_id: int = 7,
	env_kwargs: dict | None = None,
) -> dict:
	"""Play one episode and return its result row."""
	spec, text = TASKS[task_id]
	env = make_env(agents, ticks, seed=seed, **(env_kwargs or {}))
	obs, _ = env.reset(seed=seed, map_id=map_id, make_task_fn=lambda: make_tasks(env, spec))
	policy = SystemOnePolicy(
		client,
		prompt_strategy=prompt_strategy,
		decision_strategy=decision_strategy,
		interval=interval,
	)
	tasks = {aid: env.agent_task_map[aid][0] for aid in env.possible_agents}
	traces: dict[int, list] = {aid: [] for aid in tasks}
	calls = input_tokens = output_tokens = deaths = errors = 0
	with ThreadPoolExecutor(max_workers=agents) as pool:
		for tick in range(ticks):
			if tick % 10 == 0:
				print(f"  {task_id}/{seed} tick {tick}: calls {calls}, errors {errors}", flush=True)
			alive = list(env.agents)
			if not alive:
				break
			snaps = [
				snapshot(
					env,
					aid,
					obs,
					task_text=text,
					task_progress=tasks[aid].progress,
					task_completed=tasks[aid].completed,
				)
				for aid in alive
			]
			decisions = list(pool.map(lambda s: safe_act(policy, s), snaps))
			for snap, decision in zip(snaps, decisions, strict=True):
				if decision.source == "error":
					errors += 1
					if errors == 1:  # a bad key or rate limit must not look like a real score
						print(f"  Jev error: {decision.error}", flush=True)
				if decision.response is None:
					continue
				calls += 1
				input_tokens += decision.response.input_tokens
				output_tokens += decision.response.output_tokens
				traces[snap.agent_id].append(
					f"tick {snap.tick}: asked because {decision.trigger}; health {snap.health}, "
					f"food {snap.food}, water {snap.water}, progress {snap.task_progress:.0%}; "
					f"chose {decision.plan_id or decision.option_id}"
				)
			obs, _r, terminated, _t, _i = env.step(
				{aid: d.action for aid, d in zip(alive, decisions, strict=True)}
			)
			deaths += sum(bool(terminated.get(aid)) for aid in alive)
	failed = [aid for aid, task in tasks.items() if not task.completed]
	return {
		"task_id": task_id,
		"task": text,
		"seed": seed,
		"agents": len(tasks),
		"completed": len(tasks) - len(failed),
		"progress": round(sum(t._max_progress for t in tasks.values()) / len(tasks), 4),
		"deaths": deaths,
		"calls": calls,
		"errors": errors,
		"input_tokens": input_tokens,
		"output_tokens": output_tokens,
		"failures": {str(aid): traces[aid][-TRACE_LEN:] for aid in failed[:2]},
	}


def summarize(episodes: list[dict]) -> dict:
	"""Totals for a set of episodes; ``score`` is the number the optimizer compares."""
	return {
		"score": score(episodes),
		"completed": f"{sum(e['completed'] for e in episodes)}/{sum(e['agents'] for e in episodes)}",
		"deaths": sum(e["deaths"] for e in episodes),
		"calls": sum(e["calls"] for e in episodes),
		"errors": sum(e.get("errors", 0) for e in episodes),
		"input_tokens": sum(e["input_tokens"] for e in episodes),
	}


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--instructions", help="text file of plan instructions; default full-json")
	parser.add_argument("--decision-strategy", default="plan", choices=["plan", "direct"])
	parser.add_argument("--interval", type=int, default=INTERVAL)
	parser.add_argument("--tasks", nargs="+", default=list(TRAIN), choices=list(TASKS))
	parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
	parser.add_argument("--agents", type=int, default=8)
	parser.add_argument("--ticks", type=int, default=100)
	parser.add_argument("--model", default=DEFAULT_MODEL)
	parser.add_argument("--dry-run", action="store_true", help="random legal answers, no key")
	parser.add_argument("--out", help="write the episode rows to this JSON file")
	return parser.parse_args()


def main() -> int:
	args = parse_args()
	if args.dry_run:
		sys.path.insert(0, str(REPO_ROOT / "scripts"))
		from play_systemone import FakeClient

		client = FakeClient(0)
	else:
		client = SystemOneClient(model=args.model)
	strategy = "full-json"
	if args.instructions:
		text = Path(args.instructions).read_text(encoding="utf-8").strip()
		strategy = tuned_strategy(Path(args.instructions).stem, text)
	episodes = []
	for task_id in args.tasks:
		for seed in args.seeds:
			row = run_episode(
				client,
				task_id,
				seed,
				prompt_strategy=strategy,
				decision_strategy=args.decision_strategy,
				interval=args.interval,
				agents=args.agents,
				ticks=args.ticks,
			)
			episodes.append(row)
			print(
				f"{task_id:<12} seed {seed}: completed {row['completed']}/{row['agents']}, "
				f"progress {row['progress']:.0%}, deaths {row['deaths']}, calls {row['calls']}, errors {row['errors']}"
			)
	print(json.dumps(summarize(episodes)))
	if args.out:
		Path(args.out).parent.mkdir(parents=True, exist_ok=True)
		Path(args.out).write_text(json.dumps(episodes, indent=1), encoding="utf-8")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
