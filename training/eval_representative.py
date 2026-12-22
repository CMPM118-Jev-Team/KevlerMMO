#!/usr/bin/env python3
"""Run the representative 32-agent PvE panel against a local Kev server.

The panel uses the official PvE environment config, start-kit RewardWrapper
masking and the held-out tasks, drawing one task per agent in fixed category
proportions (``llm_harness.benchmark``). It is the 3-seed selection metric used
alongside the canonical one-episode ``scripts/eval_official.py`` benchmark.
"""

# ruff: noqa: E402, T201  (CLI script: sys.path first, print output)
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

import nmmo

from agent_zoo.neurips23_start_kit import RewardWrapper
from llm_harness.actions import fallback
from llm_harness.adapter import snapshot
from llm_harness.benchmark import category_for, select_panel, summarize
from llm_harness.env import HarnessConfig, load_tasks, make_task_list
from llm_harness.policy import Decision, SystemOnePolicy
from llm_harness.systemone import SystemOneClient, SystemOneError

TASK_FILE = REPO_ROOT / "neurips23_evaluation" / "heldout_task_with_embedding.pkl"
TICKS = 1024
KEV_URL = "http://127.0.0.1:8008"


def make_env(agents: int, ticks: int, npc: int, seed: int):
	"""Official PvE eval config with a smaller agent count and horizon."""
	config = HarnessConfig(agents, ticks, path_maps="maps/pve_eval/")
	config.set("TASK_EMBED_DIM", 2048)
	config.set("NPC_N", npc)
	config.set("RESOURCE_RESILIENT_POPULATION", 0)
	config.set("COMBAT_SPAWN_IMMUNITY", 20)
	config.set("PLAYER_DEATH_FOG", None)
	config.set("TERRAIN_FLIP_SEED", True)
	config.set("MAP_N", 4)
	return nmmo.Env(config, seed=seed)


def safe_act(policy: SystemOnePolicy, snap) -> Decision:
	"""Act, falling back to the legal menu on a model-server error."""
	try:
		return policy.act(snap)
	except SystemOneError as exc:
		return Decision(fallback(snap.options), "error", error=str(exc))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--agents", type=int, default=32)
	parser.add_argument("--npc", type=int, default=256)
	parser.add_argument("--map-id", default="1")
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--ticks", type=int, default=TICKS)
	parser.add_argument("--strategy", choices=["direct", "plan"], default="plan")
	parser.add_argument("--stratified", action="store_true")
	parser.add_argument("--official-seed", action="store_true")
	parser.add_argument("--out", default="")
	return parser.parse_args(argv)


def select_tasks(args: argparse.Namespace) -> tuple[list, list[tuple[str, int]]]:
	"""Pick the task panel; ``--stratified`` cycles categories without a cap."""
	specs = load_tasks(TASK_FILE)
	names = [spec.name for spec in specs]
	if args.stratified:
		order = list(range(len(names)))
		random.Random(args.seed).shuffle(order)
		selection: list[tuple[str, int]] = []
		while len(selection) < args.agents:
			selection.extend((category_for(names[i]), i) for i in order)
		return specs, selection[: args.agents]
	selection = select_panel(names, args.seed)
	if args.agents % len(selection) == 0:
		selection = selection * (args.agents // len(selection))
	else:
		raise SystemExit("agents must be a multiple of 32 for this probe")
	return specs, selection


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	random.seed(args.seed)
	np.random.seed(args.seed)
	specs, selection = select_tasks(args)
	panel = [specs[i] for _, i in selection]
	base = make_env(args.agents, args.ticks, args.npc, args.seed)
	chosen_maps = []
	orig_load = base._load_map_file

	def load_map(map_id=None):
		if map_id is None:
			map_id = int(base._np_random.integers(base.config.MAP_N)) + 1
		chosen_maps.append(map_id)
		return orig_load(map_id)

	base._load_map_file = load_map
	raw = RewardWrapper(base, eval_mode=True, early_stop_agent_num=0)
	reset_seed = hash(1000 * args.seed) if args.official_seed else args.seed
	reset_kwargs = {"seed": reset_seed, "make_task_fn": partial(make_task_list, base, panel)}
	if args.map_id != "sample":
		reset_kwargs["map_id"] = int(args.map_id)
	obs, _ = raw.reset(**reset_kwargs)
	agent_ids = list(base.possible_agents)
	categories = {agent_ids[i]: selection[i][0] for i in range(len(selection))}
	progress = dict.fromkeys(agent_ids, 0.0)
	completed = dict.fromkeys(agent_ids, False)
	length = dict.fromkeys(agent_ids, args.ticks)
	client = SystemOneClient("local", base_url=KEV_URL, model="kev-latest")
	policy = SystemOnePolicy(client, prompt_strategy="full-json", decision_strategy=args.strategy)
	started = time.perf_counter()
	agent_ticks = calls = errors = 0
	last_reward: dict = {}
	with ThreadPoolExecutor(max_workers=args.agents) as pool:
		for tick in range(1, args.ticks + 1):
			alive = list(raw.agents)
			if not alive:
				break
			snaps = [snapshot(base, aid, obs, reward=last_reward.get(aid, 0.0)) for aid in alive]
			decisions = list(pool.map(partial(safe_act, policy), snaps))
			actions = {aid: d.action for aid, d in zip(alive, decisions, strict=True)}
			obs, step_rewards, terminated, truncated, _ = raw.step(actions)
			last_reward = step_rewards
			agent_ticks += len(alive)
			for d in decisions:
				calls += d.source == "model"
				errors += d.source == "error"
			for aid in alive:
				if terminated.get(aid) or truncated.get(aid):
					length[aid] = tick
			for aid in agent_ids:
				tasks = base.agent_task_map.get(aid) or ()
				if tasks:
					progress[aid] = float(tasks[0].progress_info["max_progress"])
					completed[aid] = progress[aid] >= 1.0
			if tick % 128 == 0:
				print(
					f"tick {tick} alive {len(alive)} calls {calls} "
					f"wall {time.perf_counter() - started:.0f}s",
					flush=True,
				)
	wall = time.perf_counter() - started
	rows = [
		{
			"agent": int(aid),
			"category": categories[aid],
			"task": spec.name,
			"progress": progress[aid],
			"completed": completed[aid],
			"length": length[aid],
		}
		for aid, spec in zip(agent_ids, panel, strict=True)
	]
	score = summarize(rows)
	summary = {
		"agents": args.agents,
		"npc": args.npc,
		"map_id": args.map_id,
		"maps": chosen_maps,
		"seed": args.seed,
		"strategy": args.strategy,
		"wall_s": round(wall, 1),
		"agent_ticks": agent_ticks,
		"calls": calls,
		"errors": errors,
		"weighted": round(score["weighted_score"], 2),
		"mean_length": round(sum(length.values()) / len(length), 1),
		"categories": {k: round(v["progress"], 3) for k, v in score["categories"].items()},
	}
	print(json.dumps(summary))
	if args.out:
		Path(args.out).write_text(
			json.dumps({"summary": summary, "score": score, "rows": rows}, indent=1),
			encoding="utf-8",
		)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
