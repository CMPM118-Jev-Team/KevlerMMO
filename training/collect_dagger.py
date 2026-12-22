#!/usr/bin/env python3
"""DAgger round: label the states the current Kev policy actually reaches.

The first supervised round only sees states Jev itself visits, so the policy
drifts into states the training set never covers (starving, off the foliage)
and never comes back. This runs Kev in the training environment and asks Jev
plan what it would do from each state Kev reached, writing the same
direct-action records the first round used.
"""

# ruff: noqa: E402, T201, B007  (CLI script: sys.path first, print output)
import argparse
import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import dill
import nmmo
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "training") not in sys.path:
	sys.path.insert(0, str(REPO_ROOT / "training"))

from collect_jev_plan import _question_labels, label_questions, option_for_decision, safe_act

from agent_zoo.neurips23_start_kit import RewardWrapper
from llm_harness.adapter import snapshot
from llm_harness.env import HarnessConfig, make_task_list
from llm_harness.policy import SystemOnePolicy
from llm_harness.prompts import build
from llm_harness.systemone import (
	DEFAULT_BASE_URL,
	DEFAULT_MODEL,
	SystemOneClient,
)

CURRICULUM = REPO_ROOT / "curriculum_generation" / "curriculum_with_embedding.pkl"


def make_policy(url: str, model: str, strategy: str) -> SystemOnePolicy:
	client = SystemOneClient(base_url=url, model=model)
	return SystemOnePolicy(
		client, prompt_strategy="full-json", decision_strategy=strategy, entity_limit=20
	)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--out", required=True)
	parser.add_argument("--episodes", type=int, default=1)
	parser.add_argument("--start-episode", type=int, default=0)
	parser.add_argument("--agents", type=int, default=32)
	parser.add_argument("--ticks", type=int, default=48)
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--kev-url", default="http://127.0.0.1:8008")
	parser.add_argument("--kev-model", default="kev-latest")
	parser.add_argument("--base-url", default=None)
	parser.add_argument("--model", default=None)
	parser.add_argument("--max-calls", type=int, default=4000)
	parser.add_argument("--curriculum", default=str(CURRICULUM))
	parser.add_argument("--append", action="store_true")
	return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	curriculum = dill.loads(Path(args.curriculum).read_bytes())
	kev = make_policy(args.kev_url, args.kev_model, "direct")
	jev = make_policy(args.base_url or DEFAULT_BASE_URL, args.model or DEFAULT_MODEL, "plan")
	out = Path(args.out)
	out.parent.mkdir(parents=True, exist_ok=True)
	mode = "a" if args.append else "w"
	records = calls = errors = agree = ticks_done = 0
	heads = Counter()
	started = time.perf_counter()
	with out.open(mode, encoding="utf-8") as handle:
		for episode in range(args.start_episode, args.start_episode + args.episodes):
			ep_seed = args.seed * 100000 + episode
			kev.states.clear()
			jev.states.clear()
			rng = random.Random(ep_seed)
			random.seed(ep_seed)
			np.random.seed(ep_seed)
			torch.manual_seed(ep_seed)
			map_id = rng.randint(1, 256)
			tasks = [rng.choice(curriculum) for _ in range(args.agents)]
			config = HarnessConfig(args.agents, args.ticks)
			config.set("TASK_EMBED_DIM", 2048)
			base = nmmo.Env(config, seed=ep_seed)
			raw = RewardWrapper(base, eval_mode=True, early_stop_agent_num=0)
			obs, _ = raw.reset(
				seed=ep_seed, map_id=map_id, make_task_fn=partial(make_task_list, base, tasks)
			)
			last_reward = {}
			ep_records = ep_calls = ep_agree = 0
			with ThreadPoolExecutor(max_workers=args.agents) as pool:
				for tick in range(1, args.ticks + 1):
					alive = list(base.agents)
					if not alive or calls >= args.max_calls:
						break
					snaps = [
						snapshot(base, aid, obs, reward=last_reward.get(aid, 0.0)) for aid in alive
					]
					# Kev drives the episode: these are the states that matter.
					kev_decisions = list(pool.map(lambda snap: safe_act(kev, snap), snaps))
					# Jev plan labels the same states, keeping its own plan per agent.
					jev_decisions = list(pool.map(lambda snap: safe_act(jev, snap), snaps))
					actions = {}
					for snap, kev_dec, jev_dec in zip(
						snaps, kev_decisions, jev_decisions, strict=True
					):
						actions[snap.agent_id] = kev_dec.action
						if jev_dec.response is not None:
							calls += 1
							ep_calls += 1
						if jev_dec.error is not None:
							errors += 1
							continue
						option = option_for_decision(snap, jev_dec)
						if option is None:
							continue
						if jev_dec.action == kev_dec.action:
							agree += 1
							ep_agree += 1
						bundle = build(
							snap,
							snap.options,
							strategy="full-json",
							kind="action",
							entity_limit=20,
						)
						if not bundle.questions:
							continue
						questions = label_questions(bundle, snap, option)
						handle.write(
							json.dumps({"state": bundle.state, "questions": questions}) + "\n"
						)
						records += 1
						ep_records += 1
						heads[_question_labels(option)["action"]] += 1
					handle.flush()
					obs, rewards, _terminated, _truncated, _ = raw.step(actions)
					last_reward = rewards
					ticks_done += 1
			base.close()
			print(
				f"episode {episode}: map={map_id} tick={tick} records={ep_records} "
				f"calls={ep_calls} agree={ep_agree / max(ep_records, 1):.3f} "
				f"total={records} total_calls={calls}",
				flush=True,
			)
	elapsed = time.perf_counter() - started
	print(
		f"done: {records} records, {calls} calls, {errors} errors, "
		f"agreement {agree / max(records, 1):.3f}, ticks {ticks_done} "
		f"in {elapsed:.1f}s; heads={dict(heads)}; out={out}",
		flush=True,
	)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
