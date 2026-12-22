#!/usr/bin/env python3
"""Run the official PvE eval protocol with a harness policy (Jev or Kev).

The default one-episode run (`--episodes 1 --seed 1`) is the project Kev
benchmark; pass `--episodes 4` for the averaged full 4x128x1024 protocol.

Mirrors evaluate.py:
- EvalConfig(EVAL_TASK_FILE, "pve"), 128 agents, 1024 ticks, maps/pve_eval
- held-out curriculum sampling through AgentTraining
- official start-kit RewardWrapper (eval_mode=True, early_stop_agent_num=0)
- per-episode reset sequence matching evaluate.py --debug, with the environment
  RNG state checkpointed so a resumed run continues the same sequence
- writes eval_pve_<seed>.json in the official result format only when every
  episode completes

Durable by default: every model call is journaled and logged to calls.jsonl,
each episode and tick is checkpointed under --out-dir, completed episodes are
skipped with --resume after restoring their saved RNG state, and a call cap or
fatal billing error stops the run while preserving everything recorded so far.
An aborted run writes eval_pve_<seed>.partial.json instead of the official file.
"""

# ruff: noqa: E402
import argparse
import copy
import json
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

import nmmo

from agent_zoo.neurips23_start_kit import RewardWrapper
from evaluate import EVAL_TASK_FILE, EvalConfig
from llm_harness.actions import fallback
from llm_harness.adapter import snapshot
from llm_harness.policy import Decision, SystemOnePolicy
from llm_harness.runlog import (
	CallRecorder,
	RunLog,
	log_decision,
)
from llm_harness.systemone import (
	DEFAULT_BASE_URL,
	DEFAULT_MODEL,
	SystemOneClient,
	SystemOneError,
)

KEV_URL = "http://127.0.0.1:8008"


def parse_args(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--policy", choices=["jev", "kev"], required=True)
	parser.add_argument(
		"--episodes", type=int, default=1, help="episodes to average (default 1 = benchmark)"
	)
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--decision-strategy", choices=["direct", "plan"], default="plan")
	parser.add_argument("--base-url", default=None)
	parser.add_argument("--model", default=None)
	parser.add_argument("--out-dir", required=True)
	parser.add_argument("--max-calls", type=int, default=0, help="0 = unlimited (Kev only)")
	parser.add_argument("--resume", action="store_true")
	parser.add_argument("--log-every", type=int, default=64)
	args = parser.parse_args(argv)
	if args.episodes <= 0:
		parser.error("--episodes must be positive")
	if args.policy == "jev" and args.max_calls <= 0:
		parser.error("--max-calls > 0 is required for paid Jev runs")
	return args


def make_client(args):
	if args.policy == "kev":
		return SystemOneClient(
			"local",
			base_url=args.base_url or KEV_URL,
			model=args.model or "kev-latest",
		)
	return SystemOneClient(
		base_url=args.base_url or DEFAULT_BASE_URL,
		model=args.model or DEFAULT_MODEL,
	)


def safe_act(policy, snap):
	try:
		return policy.act(snap)
	except SystemOneError as exc:
		return Decision(fallback(snap.options), "error", error=str(exc))


def _merge(out: dict, ep_out: dict) -> None:
	for key, values in ep_out.items():
		out.setdefault(key, []).extend(values)


def _plan_age(tracker: dict, snap, decision) -> int | None:
	plan_id = getattr(decision, "plan_id", None)
	aid = snap.agent_id
	if not plan_id:
		tracker.pop(aid, None)
		return None
	entry = tracker.get(aid)
	if entry is None or entry[0] != plan_id:
		tracker[aid] = (plan_id, snap.tick)
		return 0
	return snap.tick - entry[1]


def capture_rng_state(env) -> dict:
	"""Snapshot the nmmo environment RNG, including its direction sequence."""
	rng = env._np_random
	return {
		"bit_generator": copy.deepcopy(rng.bit_generator.state),
		"direction_seq": [int(value) for value in rng._dir_seq],
		"direction_idx": int(rng._dir_idx),
	}


def restore_rng_state(env, state: dict) -> None:
	"""Restore an nmmo environment RNG snapshot."""
	rng = env._np_random
	rng.bit_generator.state = copy.deepcopy(state["bit_generator"])
	rng._dir_seq = [int(value) for value in state["direction_seq"]]
	rng._dir_idx = int(state["direction_idx"])


def run_episode(
	args, env, raw, policy, pool, recorder, runlog, episode, seed, out, counters, ticks, config
):
	ep_out = {}
	ep_errors = 0
	last_reward = {}
	ticks_run = 0
	abort = None
	plan_tracker = {}
	episode_start = time.perf_counter()
	if episode == 0:
		# PettingZooMultiEnv passes hash(1000 * config.seed + idx) to nmmo.
		obs, _ = raw.reset(seed=hash(1000 * seed))
	else:
		obs, _ = raw.reset()
	runlog.heartbeat(episode=episode, tick=0)
	try:
		for tick in range(1, 1025):
			alive = list(raw.agents)
			if not alive:
				break
			snaps = [snapshot(env, aid, obs, reward=last_reward.get(aid, 0.0)) for aid in alive]

			def act_one(snap):
				context = {
					"episode": episode,
					"tick": snap.tick,
					"agent": snap.agent_id,
					"strategy": args.decision_strategy,
				}
				with recorder.context(**context):
					decision = safe_act(policy, snap)
					age = None
					if args.decision_strategy == "plan":
						age = _plan_age(plan_tracker, snap, decision)
					log_decision(
						recorder,
						runlog,
						decision,
						snap,
						strategy=args.decision_strategy,
						plan_age_ticks=age,
					)
					return decision

			decisions = list(pool.map(act_one, snaps))
			actions = {aid: d.action for aid, d in zip(alive, decisions, strict=True)}
			counters["agent_ticks"] += len(alive)
			for d in decisions:
				counters["calls"] += d.source == "model"
				counters["errors"] += d.source == "error"
				ep_errors += d.source == "error"
				if d.response is not None:
					ticks.setdefault("latencies", []).append(d.response.latency_ms)
			obs, step_rewards, _terminated, _truncated, infos = raw.step(actions)
			last_reward = step_rewards
			ticks_run += 1
			updates = {}
			for info in infos.values():
				if "length" in info:
					ep_out.setdefault("length", []).append(info["length"])
					updates.setdefault("length", []).append(info["length"])
				curriculum = info.get("curriculum")
				if curriculum:
					for task_name, value in curriculum.items():
						ep_out.setdefault(f"curriculum/{task_name}", []).append(value[0])
						updates.setdefault(f"curriculum/{task_name}", []).append(value[0])
			runlog.append(
				f"episodes/episode_{episode}.jsonl",
				{"tick": tick, "alive": len(alive), "updates": updates},
			)
			runlog.heartbeat(episode=episode, tick=tick)
			if args.log_every and (tick % args.log_every == 0 or tick == 1024 or not raw.agents):
				print(
					f"ep {episode} tick {tick:4d} alive {len(alive):3d} "
					f"calls {counters['calls']} errors {counters['errors']}",
					flush=True,
				)
	except (KeyboardInterrupt, Exception) as exc:
		abort = exc
	finally:
		elapsed = time.perf_counter() - episode_start
		if abort is None:
			complete = ep_errors == 0 and len(ep_out.get("length", [])) == len(env.possible_agents)
			status = "complete" if complete else "incomplete"
		else:
			complete = False
			status = "aborted"
		episode_summary = {
			"episode": episode,
			"status": status,
			"ticks_run": ticks_run,
			"wall_s": elapsed,
			"errors": ep_errors,
			"complete": complete,
		}
		if abort is not None:
			episode_summary["error"] = f"{type(abort).__name__}: {abort}"
			runlog.write_json(f"episodes/episode_{episode}.partial.json", episode_summary)
		print(
			f"episode {episode} {status}: ticks {ticks_run}, wall {elapsed:.1f}s, "
			f"errors {ep_errors}, complete {complete}",
			flush=True,
		)
	if complete:
		runlog.write_json(f"episodes/episode_{episode}.rng.json", capture_rng_state(env))
		runlog.write_json(f"episodes/episode_{episode}.json", ep_out)
		runlog.checkpoint(f"episode_{episode}", ep_out)
		_merge(out, ep_out)
	return complete, abort


def write_summary(runlog, out_dir, args, out, counters, ticks, wall, completed, aborted, error):
	complete = not aborted and len(completed) == args.episodes
	result_path = out_dir / (
		f"eval_pve_{args.seed}.json" if complete else f"eval_pve_{args.seed}.partial.json"
	)
	runlog.write_json(result_path.name, {args.policy: out})
	started = runlog.records("calls_started.jsonl")
	finished = runlog.records("calls.jsonl")
	lat = ticks.get("latencies", [])
	summary = {
		"policy": args.policy,
		"seed": args.seed,
		"episodes": args.episodes,
		"completed_episodes": completed,
		"decision_strategy": args.decision_strategy,
		"status": "complete" if complete else "aborted",
		"aborted": not complete,
		"error": error if complete else (error or "run did not complete all episodes"),
		"wall_s": wall,
		"calls": len(started),
		"finished_calls": len(finished),
		"errors": sum(1 for record in finished if record.get("source") == "error"),
		"agent_ticks": counters["agent_ticks"],
		"max_calls": runlog.max_calls,
		"latency_ms_p50": median(lat) if lat else 0.0,
		"result_path": str(result_path),
		"lengths": len(out.get("length", [])),
		"tasks": len([k for k in out if k.startswith("curriculum/")]),
	}
	runlog.write_json("harness_summary.json", summary)
	runlog.update_manifest(status=summary["status"], ended_at=time.time(), error=summary["error"])
	print(json.dumps(summary, indent=2), flush=True)
	return summary


def main(argv=None):
	args = parse_args(argv)
	out_dir = Path(args.out_dir)
	config = {
		"policy": args.policy,
		"seed": args.seed,
		"episodes": args.episodes,
		"decision_strategy": args.decision_strategy,
		"model": args.model or (DEFAULT_MODEL if args.policy == "jev" else "kev-latest"),
	}
	try:
		runlog = RunLog(out_dir, config=config, max_calls=args.max_calls, resume=args.resume)
	except (FileExistsError, ValueError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 2
	if args.max_calls:
		runlog.update_manifest(max_calls=args.max_calls)
	runlog.update_manifest(status="running", pid=os.getpid())
	max_calls = runlog.max_calls

	def _stop(signum, _frame):
		raise KeyboardInterrupt(f"signal {signum}")

	previous = signal.signal(signal.SIGTERM, _stop)
	started = time.perf_counter()
	out = {"length": []}
	counters = {"calls": 0, "errors": 0, "agent_ticks": 0}
	ticks = {}
	completed = []
	aborted = False
	error = None
	try:
		env = nmmo.Env(EvalConfig(str(REPO_ROOT / EVAL_TASK_FILE), "pve"))
		raw = RewardWrapper(env, eval_mode=True, early_stop_agent_num=0)
		recorder = CallRecorder(make_client(args), runlog, max_calls=max_calls)
		policy = SystemOnePolicy(
			recorder,
			prompt_strategy="full-json",
			decision_strategy=args.decision_strategy,
		)
		with ThreadPoolExecutor(max_workers=len(env.possible_agents)) as pool:
			for episode in range(args.episodes):
				ep_path = out_dir / "episodes" / f"episode_{episode}.json"
				cached = None
				if args.resume and ep_path.exists():
					cached = json.loads(ep_path.read_text(encoding="utf-8"))
				elif runlog.is_checkpointed(f"episode_{episode}"):
					cached = runlog.read_checkpoint(f"episode_{episode}")
				if cached is not None:
					rng_state = runlog.read_json(f"episodes/episode_{episode}.rng.json")
					if rng_state is None:
						raise ValueError(
							f"episode {episode} has no saved RNG state; "
							"cannot resume the official sequence exactly"
						)
					restore_rng_state(env, rng_state)
					_merge(out, cached)
					completed.append(episode)
					print(f"episode {episode} skipped (already complete)", flush=True)
					continue
				done, episode_abort = run_episode(
					args,
					env,
					raw,
					policy,
					pool,
					recorder,
					runlog,
					episode,
					args.seed,
					out,
					counters,
					ticks,
					config,
				)
				if done:
					completed.append(episode)
				if episode_abort is not None:
					aborted = True
					error = f"{type(episode_abort).__name__}: {episode_abort}"
					break
				if not done:
					aborted = True
					error = "episode incomplete"
					break
	except (KeyboardInterrupt, Exception) as exc:
		aborted = True
		error = f"{type(exc).__name__}: {exc}"
	finally:
		signal.signal(signal.SIGTERM, previous)
		wall = time.perf_counter() - started
		summary = write_summary(
			runlog, out_dir, args, out, counters, ticks, wall, completed, aborted, error
		)
	if summary["status"] != "complete":
		return 2
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
