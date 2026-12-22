#!/usr/bin/env python3
"""Collect Kev training data from Jev's plan control.

Runs Jev plan control on training maps with curriculum-sampled tasks. With
``--record direct`` (the default) it writes one action-question record per live
agent-tick, labelled from the legal action the plan took. With ``--record plan``
it writes one plan-question record per Jev plan decision, with ``weight`` = the
number of agent-ticks that plan governed, for weighted plan-mode SFT.
"""

# ruff: noqa: E402, T201, B007, RUF059  (CLI script: sys.path first, print output)
import argparse
import copy
import json
import random
import sys
import time
from collections import Counter
from collections.abc import Callable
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

from agent_zoo.neurips23_start_kit import RewardWrapper
from llm_harness.actions import action_for, fallback, option_id_for
from llm_harness.adapter import snapshot
from llm_harness.env import HarnessConfig, make_task_list
from llm_harness.fake_client import FakeClient
from llm_harness.perception import DIRECTIONS, STYLES
from llm_harness.policy import Decision, SystemOnePolicy
from llm_harness.prompts import build
from llm_harness.questions import (
	ACTION_QUESTION,
	ATTACK_STYLE_QUESTION,
	ATTACK_TARGET_QUESTION,
	BUY_QUESTION,
	DESTROY_QUESTION,
	GIVE_GOLD_AMOUNT_QUESTION,
	GIVE_GOLD_TARGET_QUESTION,
	GIVE_ITEM_QUESTION,
	GIVE_TARGET_QUESTION,
	MOVE_QUESTION,
	SELL_ITEM_QUESTION,
	SELL_PRICE_QUESTION,
	USE_QUESTION,
	compose_action,
)
from llm_harness.systemone import (
	DEFAULT_BASE_URL,
	DEFAULT_MODEL,
	SystemOneClient,
	SystemOneError,
)

CURRICULUM = REPO_ROOT / "curriculum_generation" / "curriculum_with_embedding.pkl"
HEAD_TO_ACTION = {
	"Move": "move",
	"Attack": "attack",
	"Use": "use",
	"Sell": "sell",
	"Buy": "buy",
	"Give": "give",
	"GiveGold": "give_gold",
	"Destroy": "destroy",
}


def _question_labels(option) -> dict[str, str]:
	"""The direct-question labels a single legal option determines."""
	head, args = option.head, option.args
	if head == "Move":
		if args["Direction"] == 4:
			return {ACTION_QUESTION: "stay"}
		return {
			ACTION_QUESTION: "move",
			MOVE_QUESTION: DIRECTIONS[args["Direction"]],
		}
	if head == "Attack":
		return {
			ACTION_QUESTION: "attack",
			ATTACK_TARGET_QUESTION: str(args["Target"]),
			ATTACK_STYLE_QUESTION: STYLES[args["Style"]],
		}
	if head == "Use":
		return {ACTION_QUESTION: "use", USE_QUESTION: str(args["InventoryItem"])}
	if head == "Destroy":
		return {ACTION_QUESTION: "destroy", DESTROY_QUESTION: str(args["InventoryItem"])}
	if head == "Sell":
		return {
			ACTION_QUESTION: "sell",
			SELL_ITEM_QUESTION: str(args["InventoryItem"]),
			SELL_PRICE_QUESTION: str(args["Price"] + 1),
		}
	if head == "Buy":
		return {ACTION_QUESTION: "buy", BUY_QUESTION: str(args["MarketItem"])}
	if head == "Give":
		return {
			ACTION_QUESTION: "give",
			GIVE_ITEM_QUESTION: str(args["InventoryItem"]),
			GIVE_TARGET_QUESTION: str(args["Target"]),
		}
	if head == "GiveGold":
		return {
			ACTION_QUESTION: "give_gold",
			GIVE_GOLD_TARGET_QUESTION: str(args["Target"]),
			GIVE_GOLD_AMOUNT_QUESTION: str(args["Price"] + 1),
		}
	return {ACTION_QUESTION: HEAD_TO_ACTION[head]}


def _default_label(qid: str, criteria: dict) -> str:
	"""A legal answer for a question the chosen option does not constrain."""
	if qid == MOVE_QUESTION and "stay" in criteria:
		return "stay"
	return next(iter(criteria))


def label_questions(bundle, snapshot_obj, option) -> dict[str, dict]:
	"""Attach the option's direct-action labels and assert they compose back."""
	determined = _question_labels(option)
	answers = {}
	labeled_questions = {}
	for qid, question in bundle.questions.items():
		criteria = question["criteria"]
		preferred = determined.get(qid)
		label = preferred if preferred in criteria else _default_label(qid, criteria)
		labeled = {**copy.deepcopy(question), "label": label}
		answers[qid] = {"choice": label}
		labeled_questions[qid] = labeled
	if compose_action(answers, snapshot_obj) != action_for(option):
		raise AssertionError(
			f"labels do not compose back to {option.option_id}: "
			f"{compose_action(answers, snapshot_obj)} != {action_for(option)}"
		)
	return labeled_questions


def plan_training_record(decision: Decision, snap, episode: int) -> dict | None:
	"""One labelled plan decision, with metadata for duration weighting."""
	if decision.response is None or decision.plan_id is None:
		return None
	questions = {}
	for qid, question in decision.questions.items():
		label = decision.response.choice(qid)
		if label not in question.get("criteria", {}):
			return None
		questions[qid] = {**question, "label": label}
	if not questions:
		return None
	return {
		"state": decision.state,
		"questions": questions,
		"tick": snap.tick,
		"agent": snap.agent_id,
		"episode": episode,
		"plan": decision.plan_id,
	}


def record_plan_tick(
	snaps: list,
	decisions: list,
	*,
	episode: int,
	pending: dict[int, list],
	flush: Callable[[int], None],
) -> tuple[int, int]:
	"""Update pending plan decisions for one tick; return (errors, skipped)."""
	errors = skipped = 0
	for snap, decision in zip(snaps, decisions, strict=True):
		if decision.error is not None:
			errors += 1
		if decision.source == "model":
			flush(snap.agent_id)
			if decision.error is None:
				record = plan_training_record(decision, snap, episode)
				if record is not None:
					pending[snap.agent_id] = [record, 1]
				else:
					skipped += 1
			else:
				skipped += 1
		elif decision.plan_id is not None:
			item = pending.get(snap.agent_id)
			if item is not None:
				item[1] += 1
	return errors, skipped


def option_for_decision(snapshot_obj, decision: Decision):
	"""The legal option matching the plan action this tick, or None."""
	if decision.option_id is not None:
		for option in snapshot_obj.options:
			if option.option_id == decision.option_id:
				return option
	option_id = option_id_for(decision.action, snapshot_obj.options)
	if option_id is not None:
		for option in snapshot_obj.options:
			if option.option_id == option_id:
				return option
	return None


def safe_act(policy: SystemOnePolicy, snap) -> Decision:
	try:
		return policy.act(snap)
	except SystemOneError as exc:
		return Decision(fallback(snap.options), "error", error=str(exc))


def make_policy(args: argparse.Namespace) -> SystemOnePolicy:
	if args.dry_run:
		client = FakeClient(args.seed)
	else:
		client = SystemOneClient(
			base_url=args.base_url or DEFAULT_BASE_URL,
			model=args.model or DEFAULT_MODEL,
		)
	return SystemOnePolicy(
		client,
		prompt_strategy="full-json",
		decision_strategy="plan",
		entity_limit=20,
	)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--out", required=True)
	parser.add_argument(
		"--record",
		choices=("direct", "plan"),
		default="direct",
		help="direct = one action record per agent-tick; plan = one plan decision per model call",
	)
	parser.add_argument("--episodes", type=int, default=1)
	parser.add_argument("--start-episode", type=int, default=0)
	parser.add_argument("--agents", type=int, default=32)
	parser.add_argument("--ticks", type=int, default=1024)
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--workers", type=int, default=0, help="0 = one per agent")
	parser.add_argument("--max-records", type=int, default=0)
	parser.add_argument("--max-calls", type=int, default=0, help="stop after this many model calls")
	parser.add_argument("--curriculum", default=str(CURRICULUM))
	parser.add_argument("--append", action="store_true")
	parser.add_argument("--dry-run", action="store_true", help="use the fake client; no API calls")
	parser.add_argument("--base-url", default=None)
	parser.add_argument("--model", default=None)
	return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	curriculum = dill.loads(Path(args.curriculum).read_bytes())
	policy = make_policy(args)
	out = Path(args.out)
	out.parent.mkdir(parents=True, exist_ok=True)
	mode = "a" if args.append else "w"
	workers = args.workers or args.agents
	records = calls = errors = skipped = 0
	heads = Counter()
	sources = Counter()
	latencies = []
	started = time.perf_counter()
	stop = False
	with out.open(mode, encoding="utf-8") as handle:
		for episode in range(args.start_episode, args.start_episode + args.episodes):
			if stop or (args.max_records and records >= args.max_records):
				break
			ep_seed = args.seed * 100000 + episode
			policy.states.clear()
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
				seed=ep_seed,
				map_id=map_id,
				make_task_fn=partial(make_task_list, base, tasks),
			)
			last_reward = {}
			ep_records = ep_calls = ep_errors = 0
			ep_start_records = records
			pending: dict[int, list] = {}

			def flush(agent_id: int, pending: dict[int, list] = pending) -> None:
				"""Write one finished plan decision with its duration weight."""
				nonlocal records, stop
				item = pending.pop(agent_id, None)
				if item is None:
					return
				record, count = item
				record["weight"] = count
				handle.write(json.dumps(record, ensure_ascii=False) + "\n")
				records += 1
				heads[record["plan"].split(":")[0]] += 1
				if args.max_records and records >= args.max_records:
					stop = True

			with ThreadPoolExecutor(max_workers=workers) as pool:
				for tick in range(1, args.ticks + 1):
					alive = list(base.agents)
					if not alive:
						break
					snaps = [
						snapshot(base, aid, obs, reward=last_reward.get(aid, 0.0)) for aid in alive
					]
					decisions = list(pool.map(lambda snap: safe_act(policy, snap), snaps))
					actions = {}
					for snap, decision in zip(snaps, decisions, strict=True):
						actions[snap.agent_id] = decision.action
						sources[decision.source] += 1
						if decision.response is not None:
							calls += 1
							ep_calls += 1
							latencies.append(decision.response.latency_ms)
					if args.record == "plan":
						tick_errors, tick_skipped = record_plan_tick(
							snaps, decisions, episode=episode, pending=pending, flush=flush
						)
						errors += tick_errors
						ep_errors += tick_errors
						skipped += tick_skipped
					else:
						for snap, decision in zip(snaps, decisions, strict=True):
							if decision.error or decision.source in ("error", "idle"):
								errors += decision.error is not None or decision.source == "error"
								ep_errors += decision.error is not None
								skipped += 1
								continue
							option = option_for_decision(snap, decision)
							if option is None:
								skipped += 1
								continue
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
							record = {"state": bundle.state, "questions": questions}
							handle.write(json.dumps(record, ensure_ascii=False) + "\n")
							records += 1
							ep_records += 1
							heads[_question_labels(option)[ACTION_QUESTION]] += 1
							if args.max_records and records >= args.max_records:
								stop = True
								break
					handle.flush()
					obs, rewards, terminated, truncated, _ = raw.step(actions)
					last_reward = rewards
					if stop:
						break
					if args.max_calls and calls >= args.max_calls:
						stop = True
						break
			for agent_id in list(pending):
				flush(agent_id)
			ep_records = records - ep_start_records
			base.close()
			print(
				f"episode {episode}: map={map_id} tick={tick} records={ep_records} "
				f"calls={ep_calls} errors={ep_errors} total={records} total_calls={calls}",
				flush=True,
			)
	elapsed = time.perf_counter() - started
	latency_text = f" p50={sorted(latencies)[len(latencies) // 2]:.1f}ms" if latencies else ""
	print(
		f"done: {records} records, {calls} calls, {errors} errors, {skipped} skipped "
		f"in {elapsed:.1f}s; heads={dict(heads)}; sources={dict(sources)}; "
		f"latency{latency_text}; out={out}",
		flush=True,
	)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
