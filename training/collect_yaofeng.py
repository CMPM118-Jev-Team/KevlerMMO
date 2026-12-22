#!/usr/bin/env python3
"""Collect direct-control training data labelled by the local yaofeng policy.

Runs yaofeng on training maps with curriculum-sampled tasks and writes one
Kev-compatible JSONL record per live agent-tick: the exact ``full-json`` state
and question battery the direct strategy serves, with every question labelled
from yaofeng's action mapped onto the harness legal menu.
"""

# ruff: noqa: E402, T201, B007  (CLI script: sys.path first, print output)
import argparse
import copy
import json
import random
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path

import dill
import nmmo
import numpy as np
import pufferlib.emulation
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from agent_zoo.neurips23_start_kit import RewardWrapper
from llm_harness.actions import action_for, fallback, option_id_for
from llm_harness.adapter import snapshot
from llm_harness.env import HarnessConfig, make_task_list
from llm_harness.perception import DIRECTIONS, STYLES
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

CURRICULUM = REPO_ROOT / "curriculum_generation" / "curriculum_with_embedding.pkl"
CHECKPOINT = "policies/yaofeng_200M.pt"
# Heads in the order we pick when yaofeng's full action touches several heads.
# Non-move heads first so item/market/combat actions are represented in the
# single-head harness menu; within each group, roughly nmmo execution order.
HEAD_PRIORITY = (
	"Use",
	"Buy",
	"Give",
	"GiveGold",
	"Destroy",
	"Attack",
	"Sell",
	"Move",
)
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


class Capture:
	"""Remember live nmmo observations before PufferLib flattens them."""

	def __init__(self, env) -> None:
		self.env = env
		self.last_obs = None
		self.last_rewards = {}

	def __getattr__(self, name):
		return getattr(self.env, name)

	def reset(self, **kwargs):
		obs, info = self.env.reset(**kwargs)
		self.last_obs = dict(obs)
		self.last_rewards = {}
		return obs, info

	def step(self, action):
		out = self.env.step(action)
		self.last_obs = dict(out[0])
		self.last_rewards = dict(out[1])
		return out


class ResetWithTasks:
	"""Give PufferLib's reset the map and task function this episode uses."""

	def __init__(self, env, tasks, map_id) -> None:
		self.env = env
		self.tasks = tasks
		self.map_id = map_id

	def __getattr__(self, name):
		return getattr(self.env, name)

	def reset(self, seed=None):
		return self.env.reset(
			seed=seed,
			map_id=self.map_id,
			make_task_fn=partial(make_task_list, self.env, self.tasks),
		)


def unflatten_action(arr: np.ndarray) -> dict[str, dict[str, int]]:
	"""Decode yaofeng's 12-head action vector into the nmmo action dict."""
	values = [int(value) for value in arr]
	return {
		"Attack": {"Style": values[0], "Target": values[1]},
		"Buy": {"MarketItem": values[2]},
		"Destroy": {"InventoryItem": values[3]},
		"Give": {"InventoryItem": values[4], "Target": values[5]},
		"GiveGold": {"Price": values[6], "Target": values[7]},
		"Move": {"Direction": values[8]},
		"Sell": {"InventoryItem": values[9], "Price": values[10]},
		"Use": {"InventoryItem": values[11]},
	}


def choose_option(snapshot_obj, action_dict):
	"""Best single-head menu option matching yaofeng's full action."""
	for head in HEAD_PRIORITY:
		if head not in action_dict:
			continue
		option_id = option_id_for({head: action_dict[head]}, snapshot_obj.options)
		if option_id is not None:
			for option in snapshot_obj.options:
				if option.option_id == option_id:
					return option
	chosen = fallback(snapshot_obj.options)
	option_id = option_id_for(chosen, snapshot_obj.options)
	for option in snapshot_obj.options:
		if option.option_id == option_id:
			return option
	return snapshot_obj.options[0]


def _fallback_key(criteria: dict, preferred: str | None = None) -> str:
	if preferred is not None and preferred in criteria:
		return preferred
	if "stay" in criteria:
		return "stay"
	return next(iter(criteria))


def label_questions(bundle, snapshot_obj, option, action_dict) -> dict[str, dict]:
	"""Return the bundle's questions with a legal criterion label attached to each."""
	answers = {}
	labeled_questions = {}
	for qid, question in bundle.questions.items():
		criteria = question["criteria"]
		preferred = None
		if qid == ACTION_QUESTION:
			if option.head == "Move" and option.args["Direction"] == 4:
				preferred = "stay"
			else:
				preferred = HEAD_TO_ACTION[option.head]
		elif qid == MOVE_QUESTION:
			direction = (
				option.args["Direction"]
				if option.head == "Move"
				else action_dict["Move"]["Direction"]
			)
			preferred = DIRECTIONS[direction] if 0 <= direction < len(DIRECTIONS) else None
		elif qid == ATTACK_TARGET_QUESTION:
			target = (
				option.args["Target"]
				if option.head == "Attack"
				else action_dict["Attack"]["Target"]
			)
			preferred = str(target)
		elif qid == ATTACK_STYLE_QUESTION:
			style = (
				option.args["Style"] if option.head == "Attack" else action_dict["Attack"]["Style"]
			)
			preferred = STYLES[style] if 0 <= style < len(STYLES) else None
		elif qid == USE_QUESTION:
			slot = (
				option.args["InventoryItem"]
				if option.head == "Use"
				else action_dict["Use"]["InventoryItem"]
			)
			preferred = str(slot)
		elif qid == DESTROY_QUESTION:
			slot = (
				option.args["InventoryItem"]
				if option.head == "Destroy"
				else action_dict["Destroy"]["InventoryItem"]
			)
			preferred = str(slot)
		elif qid == SELL_ITEM_QUESTION:
			slot = (
				option.args["InventoryItem"]
				if option.head == "Sell"
				else action_dict["Sell"]["InventoryItem"]
			)
			preferred = str(slot)
		elif qid == SELL_PRICE_QUESTION:
			price = option.args["Price"] if option.head == "Sell" else action_dict["Sell"]["Price"]
			preferred = str(price + 1)
		elif qid == BUY_QUESTION:
			preferred = str(action_dict["Buy"]["MarketItem"])
		elif qid == GIVE_ITEM_QUESTION:
			slot = (
				option.args["InventoryItem"]
				if option.head == "Give"
				else action_dict["Give"]["InventoryItem"]
			)
			preferred = str(slot)
		elif qid == GIVE_TARGET_QUESTION:
			target = (
				option.args["Target"] if option.head == "Give" else action_dict["Give"]["Target"]
			)
			preferred = str(target)
		elif qid == GIVE_GOLD_TARGET_QUESTION:
			target = (
				option.args["Target"]
				if option.head == "GiveGold"
				else action_dict["GiveGold"]["Target"]
			)
			preferred = str(target)
		elif qid == GIVE_GOLD_AMOUNT_QUESTION:
			price = (
				option.args["Price"]
				if option.head == "GiveGold"
				else action_dict["GiveGold"]["Price"]
			)
			preferred = str(price + 1)
		label = _fallback_key(criteria, preferred)
		labeled = {**copy.deepcopy(question), "label": label}
		answers[qid] = {"choice": label}
		labeled_questions[qid] = labeled
	if compose_action(answers, snapshot_obj) != action_for(option):
		raise AssertionError(
			f"labels do not compose back to {option.option_id}: "
			f"{compose_action(answers, snapshot_obj)} != {action_for(option)}"
		)
	return labeled_questions


def episode_env(seed: int, map_id: int, agents: int, ticks: int, tasks):
	config = HarnessConfig(agents, ticks)
	config.set("TASK_EMBED_DIM", 2048)
	base = nmmo.Env(config, seed=seed)
	raw = RewardWrapper(base, eval_mode=True, early_stop_agent_num=0)
	capture = Capture(ResetWithTasks(raw, tasks, map_id))
	env = pufferlib.emulation.PettingZooPufferEnv(capture)
	return base, capture, env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--out", required=True)
	parser.add_argument("--episodes", type=int, default=1)
	parser.add_argument("--start-episode", type=int, default=0)
	parser.add_argument("--agents", type=int, default=32)
	parser.add_argument("--ticks", type=int, default=128)
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--checkpoint", default=CHECKPOINT)
	parser.add_argument("--device", default="cuda")
	parser.add_argument("--max-records", type=int, default=0)
	parser.add_argument("--curriculum", default=str(CURRICULUM))
	parser.add_argument("--append", action="store_true")
	return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	curriculum = dill.loads(Path(args.curriculum).read_bytes())
	path = Path(args.checkpoint)
	path = path if path.is_absolute() else REPO_ROOT / path
	model = torch.load(str(path), map_location=args.device, weights_only=False).eval()
	out = Path(args.out)
	out.parent.mkdir(parents=True, exist_ok=True)
	mode = "a" if args.append else "w"
	records = 0
	heads = Counter()
	started = time.perf_counter()
	with out.open(mode, encoding="utf-8") as handle:
		for episode in range(args.start_episode, args.start_episode + args.episodes):
			if args.max_records and records >= args.max_records:
				break
			ep_seed = args.seed * 100000 + episode
			rng = random.Random(ep_seed)
			random.seed(ep_seed)
			np.random.seed(ep_seed)
			torch.manual_seed(ep_seed)
			if args.device.startswith("cuda"):
				torch.cuda.manual_seed_all(ep_seed)
			map_id = rng.randint(1, 256)
			tasks = [rng.choice(curriculum) for _ in range(args.agents)]
			base, capture, env = episode_env(ep_seed, map_id, args.agents, args.ticks, tasks)
			obs, _ = env.reset(seed=ep_seed)
			agent_ids = list(base.possible_agents)
			hidden = None
			last_reward = {}
			ep_records = 0
			for tick in range(1, args.ticks + 1):
				alive = list(base.agents)
				if not alive:
					break
				obs_dict = capture.last_obs
				x = torch.as_tensor(
					np.array([obs[aid] for aid in agent_ids], np.float32),
					device=args.device,
				)
				with torch.no_grad():
					actions, _, _, _, hidden = model(x, hidden)
				decoded = actions.cpu().numpy()
				action_map = {aid: decoded[index] for index, aid in enumerate(agent_ids)}
				action_dicts = {
					aid: unflatten_action(decoded[index]) for index, aid in enumerate(agent_ids)
				}
				if args.max_records:
					remaining = args.max_records - records
					if remaining <= 0:
						break
				for aid in alive:
					snap = snapshot(base, aid, obs_dict, reward=last_reward.get(aid, 0.0))
					bundle = build(
						snap,
						snap.options,
						strategy="full-json",
						kind="action",
						entity_limit=20,
					)
					if not bundle.questions:
						continue
					action_dict = action_dicts[aid]
					option = choose_option(snap, action_dict)
					heads[
						HEAD_TO_ACTION[option.head]
						if not (option.head == "Move" and option.args["Direction"] == 4)
						else "stay"
					] += 1
					questions = label_questions(bundle, snap, option, action_dict)
					record = {"state": bundle.state, "questions": questions}
					handle.write(json.dumps(record, ensure_ascii=False) + "\n")
					records += 1
					ep_records += 1
					if args.max_records and records >= args.max_records:
						break
				handle.flush()
				obs, _, _, _, _ = env.step(action_map)
				last_reward = capture.last_rewards
				if args.max_records and records >= args.max_records:
					break
			print(
				f"episode {episode}: map={map_id} records={ep_records} total={records}",
				flush=True,
			)
			env.close()
	print(
		f"done: {records} records in {time.perf_counter() - started:.1f}s; heads={dict(heads)}; out={out}",
		flush=True,
	)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
