#!/usr/bin/env python3
"""Prompt and decision autoregression for Jev in Neural MMO.

``prompt``: Jev plays the TRAIN tasks; Claude reads every earlier set of plan
instructions with its score and the failures of the best one, and writes new
instructions. A child replaces the best only if it scores ``--margin`` higher.
At the end the best and the starting instructions replay TRAIN and HOLDOUT on
fresh seeds. Only the wording changes; the decision settings stay fixed.

``decision``: the wording stays fixed and a grid of decision settings (strategy
and re-ask interval) is scored, with calls reported next to every score.

    python scripts/autoreg.py prompt --dry-run --name smoke --generations 1
    python scripts/autoreg.py prompt --name first --generations 4 --children 3
    python scripts/autoreg.py decision --name grid --intervals 5 10 20

Results go to runs/autoreg/<name>/: history.jsonl (resumable), best.txt, report.json.
"""

# ruff: noqa: E402  (the repo root must be on sys.path before first-party imports)
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
	if str(path) not in sys.path:
		sys.path.insert(0, str(path))

from autoreg_eval import HOLDOUT, TASKS, TRAIN, run_episode, summarize
from play_systemone import FakeClient

from chat_clients.http import AnthropicChat, ChatResult
from llm_harness.prompts.autoreg import (
	BASE_INSTRUCTIONS,
	MAX_RATIO,
	check_instructions,
	extract,
	meta_prompt,
	tuned_strategy,
)
from llm_harness.systemone import DEFAULT_MODEL, SystemOneClient

SYSTEM = (
	"You improve the instructions of one typed question that TypeSafe's Jev answers while "
	"playing Neural MMO, a survival game with NPCs, foraging, skills, combat and a market. "
	"Jev never writes text: it reads a JSON state (keys: tick, ticks_left, you, task, map, "
	"entities, inventory, market, legal, history, plan) and picks one plan id from the "
	"question's criteria (drink, forage, fish, herb, ore, tree, crystal, attack:<id>, flee, "
	"use:<slot>, trades, stay). The chosen plan runs over several ticks. You change only the "
	"instructions text. Refer to state fields in backticks, e.g. `you.food`, `task.text`, "
	"`task.progress`, `plan.asked_because`. Keep `you` and `task.text`. Never name a "
	"specific task: the same instructions are used for every task."
)
EDITS = (
	"Add or change rules that directly prevent the failures listed above.",
	"Replace narrow rules with general priorities that also work for unseen tasks.",
	"Reorder the instructions so the most important rule comes first; keep rules that worked.",
	"Make the instructions shorter: drop rules that did not help, merge duplicates.",
)


class EchoChat:
	"""Free stand-in for Claude: the best instructions plus one fixed rule."""

	def complete(self, *, system: str, user: str) -> ChatResult:
		best = extract(user.split("Failures of the best")[0]) or BASE_INSTRUCTIONS
		rule = " Drink or forage before `you.water` or `you.food` reaches 30."
		return ChatResult(text=f"<instructions>{best}{rule}</instructions>", usage={})


def failure_text(episodes: list[dict], limit: int = 6) -> str:
	"""Worst tasks first, each with the last model decisions of agents that failed."""
	lines = []
	for ep in sorted(episodes, key=lambda e: e["progress"])[:limit]:
		if ep["completed"] == ep["agents"]:
			continue
		lines.append(
			f'Task "{ep["task"]}": completed {ep["completed"]}/{ep["agents"]}, deaths {ep["deaths"]}'
		)
		lines += [f"  agent {aid}: " + " | ".join(t) for aid, t in ep["failures"].items()]
	return "\n".join(lines) or "No failures."


class Runner:
	"""Scores settings, appends every result to history.jsonl and reuses it on resume."""

	def __init__(self, args) -> None:
		self.args = args
		self.dir = REPO_ROOT / "runs" / "autoreg" / args.name
		self.dir.mkdir(parents=True, exist_ok=True)
		self.path = self.dir / "history.jsonl"
		lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
		self.history = [json.loads(line) for line in lines]
		self.client = FakeClient(0) if args.dry_run else SystemOneClient(model=args.model)

	def score(self, entry: dict, tasks, seeds, record: bool = True) -> dict:
		"""Play ``tasks`` x ``seeds`` with the entry's settings and add the summary."""
		strategy = tuned_strategy(entry["id"], entry["instructions"])
		episodes = [
			run_episode(
				self.client,
				task,
				seed,
				prompt_strategy=strategy,
				decision_strategy=entry.get("decision_strategy", "plan"),
				interval=entry.get("interval", self.args.interval),
				agents=self.args.agents,
				ticks=self.args.ticks,
			)
			for task in tasks
			for seed in seeds
		]
		entry = {**entry, **summarize(episodes), "failures": failure_text(episodes)}
		print(
			f"{entry['id']:<22} score {entry['score']:6.2f}  completed {entry['completed']:>6}  "
			f"deaths {entry['deaths']:>3}  calls {entry['calls']:>5}  errors {entry['errors']}",
			flush=True,
		)
		if record:
			self.history.append(entry)
			with self.path.open("a", encoding="utf-8") as out:
				out.write(json.dumps(entry) + "\n")
		return entry


def propose(chat, runner: Runner, best: dict, edit: str, banned: list[str]) -> str | None:
	"""Ask the optimizer for one child; retry once with the check's errors."""
	limit = int(len(best["instructions"]) * MAX_RATIO)
	user = (
		meta_prompt(runner.history, best["failures"], edit) + f" Keep it under {limit} characters."
	)
	for _ in range(2):
		text = extract(chat.complete(system=SYSTEM, user=user).text)
		errors = (
			["no <instructions> block"]
			if text is None
			else check_instructions(text, reference=best["instructions"], banned=banned)
		)
		if not errors:
			return text
		print(f"  rejected: {'; '.join(errors)}")
		user += "\n\nYour last answer was rejected: " + "; ".join(errors)
	return None


def prompt_mode(args, runner: Runner) -> None:
	chat = EchoChat() if args.dry_run else AnthropicChat(model=args.optimizer_model)
	banned = [text.rstrip(".") for _, text in TASKS.values()]
	if not runner.history:
		seed_text = (
			Path(args.start).read_text(encoding="utf-8").strip()
			if args.start
			else BASE_INSTRUCTIONS
		)
		runner.score({"id": "start", "gen": 0, "instructions": seed_text}, list(TRAIN), args.seeds)
	start = runner.history[0]
	best = max(runner.history, key=lambda h: h["score"])
	stale, first_gen = 0, max(h["gen"] for h in runner.history) + 1
	for gen in range(first_gen, first_gen + args.generations):
		children = []
		for i in range(args.children):
			edit = EDITS[(gen * args.children + i) % len(EDITS)]
			text = propose(chat, runner, best, edit, banned)
			if text is not None:
				entry = {"id": f"g{gen}c{i}", "gen": gen, "edit": edit, "instructions": text}
				children.append(runner.score(entry, list(TRAIN), args.seeds))
		top = max(children, key=lambda c: c["score"], default=None)
		if top and top["score"] >= best["score"] + args.margin:
			print(f"new best {top['id']}: {best['score']} -> {top['score']}")
			best, stale = top, 0
		elif (stale := stale + 1) >= args.patience:
			print("no improvement; stopping")
			break
	confirm = [*TRAIN, *HOLDOUT]
	report = {
		name: runner.score(
			{**entry, "id": f"confirm-{name}"}, confirm, args.confirm_seeds, record=False
		)
		for name, entry in (("start", start), ("best", best))
	}
	(runner.dir / "best.txt").write_text(best["instructions"], encoding="utf-8")
	(runner.dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def decision_mode(args, runner: Runner) -> None:
	text = Path(args.start).read_text(encoding="utf-8").strip() if args.start else BASE_INSTRUCTIONS
	grid = [("plan", i) for i in args.intervals] + [("direct", 1)] * args.include_direct
	for strategy, interval in grid:
		entry_id = f"{strategy}-i{interval}"
		if any(h["id"] == entry_id for h in runner.history):
			continue
		entry = {
			"id": entry_id,
			"gen": 0,
			"instructions": text,
			"decision_strategy": strategy,
			"interval": interval,
		}
		runner.score(entry, list(TRAIN), args.seeds)
	print("\nscore / calls, best first:")
	for h in sorted(runner.history, key=lambda h: -h["score"]):
		print(f"  {h['id']:<14} {h['score']:6.2f}  calls {h['calls']}")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("mode", choices=["prompt", "decision"])
	parser.add_argument("--name", required=True, help="folder under runs/autoreg/")
	parser.add_argument("--start", help="instructions file to start from; default full-json")
	parser.add_argument("--generations", type=int, default=4)
	parser.add_argument("--children", type=int, default=3)
	parser.add_argument("--margin", type=float, default=2.0)
	parser.add_argument("--patience", type=int, default=2)
	parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
	parser.add_argument("--confirm-seeds", type=int, nargs="+", default=[11, 12, 13])
	parser.add_argument("--interval", type=int, default=10)
	parser.add_argument("--intervals", type=int, nargs="+", default=[5, 10, 20])
	parser.add_argument("--include-direct", type=int, choices=[0, 1], default=1)
	parser.add_argument("--agents", type=int, default=8)
	parser.add_argument("--ticks", type=int, default=100)
	parser.add_argument("--model", default=DEFAULT_MODEL)
	parser.add_argument("--optimizer-model", default="claude-sonnet-5-5")
	parser.add_argument("--dry-run", action="store_true", help="fake Jev and fake Claude, free")
	return parser.parse_args()


def main() -> int:
	args = parse_args()
	runner = Runner(args)
	(prompt_mode if args.mode == "prompt" else decision_mode)(args, runner)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
