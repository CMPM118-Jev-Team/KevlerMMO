#!/usr/bin/env python3
"""Prompt and decision autoregression for Jev in Neural MMO.

``prompt``: Jev plays the TRAIN tasks with a prompt pack (plan instructions,
hints on each plan's description, trade follow-up questions). Each generation:

1. Claude writes children, each editing one part of the best pack, from every
   earlier pack with its score and the failures of the best one.
2. A child replaces the best only if it scores ``margin`` higher.
3. Control: the best pack is replayed on the same seeds to measure chance noise.
4. Supervisor: Claude reviews run health and may change bounded settings
   (margin, children, which part to edit), revert to an earlier pack, or stop.
5. Meta-optimizer: Claude rewrites the edit strategies and a note for step 1.

At the end the best and the starting packs replay TRAIN and HOLDOUT on fresh
seeds. Jev calls are capped by ``--max-calls``.

``decision``: the wording stays fixed and a grid of decision settings (strategy
and re-ask interval) is scored, with calls reported next to every score.

    python scripts/autoreg.py prompt --dry-run --name smoke --generations 2
    python scripts/autoreg.py prompt --name v21 --generations 4 --children 3
    python scripts/autoreg.py decision --name grid --intervals 5 10 20

Results go to runs/autoreg/<name>/: history.jsonl (every scored pack, resumable),
state.json (settings the supervisor and meta-optimizer changed), audit.md (one
section per generation), best_pack.json, best.txt and report.json.
Rerunning the same --name resumes; margin and children then come from state.json.
"""

# ruff: noqa: E402  (the repo root must be on sys.path before first-party imports)
import argparse
import json
import re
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
	PARTS,
	as_pack,
	base_pack,
	check_pack,
	extract_pack,
	merge_part,
	meta_prompt,
	tuned_strategy,
)
from llm_harness.prompts.autoreg_review import (
	health,
	meta_request,
	parse_meta,
	parse_review,
	review_request,
	strategy_stats,
)
from llm_harness.systemone import DEFAULT_MODEL, SystemOneClient

SYSTEM = (
	"You improve the prompt pack that TypeSafe's Jev reads while playing Neural MMO, a "
	"survival game with NPCs, foraging, skills, combat and a market. Jev never writes text: it "
	"reads a JSON state (keys: tick, ticks_left, you, task, map, entities, inventory, market, "
	"your_sales, legal, history, plan) and picks one plan id from the plan question's criteria "
	"(drink, forage, fish, herb, ore, tree, crystal, attack:<id>, flee, use:<slot>, sell, buy, "
	"give, give_gold, destroy, stay); a chosen plan runs over several ticks. The pack has three "
	'parts: "instructions" (the plan question\'s instructions; keep `you` and `task.text`), '
	'"hints" (plan kind -> one sentence appended to that plan\'s description, under 160 '
	'characters) and "trade" (trade follow-up question name, e.g. sell_item, sell_price, '
	"buy_listing, give_item, give_to, give_gold_to, give_gold_amount, destroy_item -> its "
	"instructions, under 300 characters). Refer to state fields and plan ids in backticks, e.g. "
	"`you.food`, `task.progress`, `flee`. Never name a specific task: the same pack is used for "
	"every task."
)
SUPERVISOR_SYSTEM = (
	"You supervise an automatic prompt-optimization run for TypeSafe's Jev playing Neural MMO. "
	"Judge whether the run is healthy: is the best score real or luck (compare the control "
	"replay noise with the margin), are Jev errors corrupting scores, are candidates being "
	"rejected, is one pack part never improving, is the Jev call budget running out. Prefer "
	"small changes. Revert only when the control replay shows the best pack was lucky."
)
META_SYSTEM = (
	"You improve the edit strategies of a prompt optimizer, using how each strategy's "
	"candidates scored against their parents."
)
EDITS = (
	"Add or change rules that directly prevent the failures listed above.",
	"Replace narrow rules with general priorities that also work for unseen tasks.",
	"Reorder by importance so the most important rule comes first; keep rules that worked.",
	"Make it shorter: drop rules that did not help, merge duplicates.",
)


class EchoChat:
	"""Free stand-in for Claude in --dry-run: small fixed edits and fixed reviews."""

	def complete(self, *, system: str, user: str) -> ChatResult:
		if system == SUPERVISOR_SYSTEM:
			text = '{"verdict": "adjust", "notes": "dry run", "set": {"margin": 3}}'
		elif system == META_SYSTEM:
			text = json.dumps({"strategies": list(EDITS[:3]), "guidance": "Dry run note."})
		else:
			pack = extract_pack(user.split("Failures of the best")[0]) or base_pack()
			part = re.search(r'Change only the "(\w+)" part', user).group(1)
			pack[part] = {
				"instructions": pack["instructions"] + " Drink or forage before 30.",
				"hints": {**pack["hints"], "flee": "Use when `you.health` is below 40."},
				"trade": {**pack["trade"], "sell_price": "Ask a fair price."},
			}[part]
			text = f"<pack>{json.dumps(pack)}</pack>"
		return ChatResult(text=text, usage={})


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
	"""Scores packs; history.jsonl, state.json and audit.md make a run resumable and readable."""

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
		strategy = tuned_strategy(entry["id"], as_pack(entry))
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

	def state(self, default: dict) -> dict:
		path = self.dir / "state.json"
		return (
			{**default, **json.loads(path.read_text(encoding="utf-8"))}
			if path.exists()
			else default
		)

	def save(self, state: dict, audit: list[str]) -> None:
		(self.dir / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
		with (self.dir / "audit.md").open("a", encoding="utf-8") as out:
			out.write("\n".join(audit) + "\n\n")
		print("\n".join(audit), flush=True)


def propose(chat, runner: Runner, best: dict, edit: str, part: str, state: dict) -> dict | None:
	"""Ask the optimizer for one child editing ``part``; retry once with the check's errors."""
	parent = as_pack(best)
	user = meta_prompt(runner.history, best["failures"], edit, part)
	if part == "instructions":
		user += f" Keep the instructions under {int(len(parent['instructions']) * MAX_RATIO)} characters."
	system = SYSTEM + (
		f"\n\nNotes from earlier generations: {state['guidance']}" if state["guidance"] else ""
	)
	for _ in range(2):
		reply = extract_pack(chat.complete(system=system, user=user).text)
		pack = merge_part(parent, reply, part) if reply else None
		if pack is None:
			errors = [f'no <pack> JSON with a "{part}" part']
		elif pack == parent:
			errors = [f'the "{part}" part is unchanged']
		else:
			errors = check_pack(pack, parent, state["banned"])
		if not errors:
			return pack
		print(f"  rejected ({part}): {'; '.join(errors)}")
		user += "\n\nYour last answer was rejected: " + "; ".join(errors)
	return None


def supervise(
	chat, runner: Runner, state: dict, stats: dict, entries: dict
) -> tuple[dict, list[str]]:
	"""Apply the supervisor's bounded changes; returns the review and audit lines."""
	review = parse_review(
		chat.complete(system=SUPERVISOR_SYSTEM, user=review_request(stats, runner.history)).text,
		entries,
	)
	applied = [f"{k} {v}" for k, v in review["set"].items()]
	state.update(review["set"])
	if "focus" in review:
		state["focus"] = review["focus"]
		applied.append(f"focus {review['focus']}")
	if "revert_to" in review:
		state["best_id"], state["stale"] = review["revert_to"], 0
		applied.append(f"revert to {review['revert_to']}")
	line = f"- supervisor: {review['verdict']}; {review['notes']} Applied: {', '.join(applied) or 'nothing'}"
	return review, [line]


def tune_meta(chat, state: dict, history: list) -> list[str]:
	"""Let the meta-optimizer rewrite the strategies and note; ignore invalid answers."""
	reply = chat.complete(
		system=META_SYSTEM,
		user=meta_request(state["strategies"], state["guidance"], strategy_stats(history)),
	).text
	strategies, guidance, errors = parse_meta(reply, state["banned"])
	if errors:
		return [f"- meta-optimizer: answer ignored ({'; '.join(errors)})"]
	state["strategies"], state["guidance"] = strategies, guidance
	return [f"- meta-optimizer: {len(strategies)} strategies; note: {guidance or '(none)'}"]


def prompt_mode(args, runner: Runner) -> None:
	chat = EchoChat() if args.dry_run else AnthropicChat(model=args.optimizer_model)
	if not runner.history:
		start = Path(args.start).read_text(encoding="utf-8").strip() if args.start else None
		pack = (
			json.loads(start)
			if start and start.startswith("{")
			else base_pack(start or BASE_INSTRUCTIONS)
		)
		runner.score({"id": "start", "gen": 0, "pack": pack}, list(TRAIN), args.seeds)
	state = runner.state(
		{
			"strategies": list(EDITS),
			"guidance": "",
			"margin": args.margin,
			"children": args.children,
			"focus": None,
			"best_id": None,
			"stale": 0,
		}
	)
	state["banned"] = [text.rstrip(".") for _, text in TASKS.values()]
	first_gen = max(h["gen"] for h in runner.history) + 1
	for gen in range(first_gen, first_gen + args.generations):
		entries = {h["id"]: h for h in runner.history if not h.get("control")}
		best = entries.get(state["best_id"]) or max(entries.values(), key=lambda h: h["score"])
		if sum(h["calls"] for h in runner.history) >= args.max_calls:
			print("Jev call budget reached; stopping")
			break
		children, rejected = [], 0
		for i in range(state["children"]):
			part = state["focus"] or PARTS[(gen * state["children"] + i) % len(PARTS)]
			edit = state["strategies"][(gen * state["children"] + i) % len(state["strategies"])]
			pack = propose(chat, runner, best, edit, part, state)
			if pack is None:
				rejected += 1
				continue
			entry = {
				"id": f"g{gen}c{i}",
				"gen": gen,
				"parent": best["id"],
				"part": part,
				"edit": edit,
				"pack": pack,
			}
			children.append(runner.score(entry, list(TRAIN), args.seeds))
		top = max(children, key=lambda c: c["score"], default=None)
		audit = [f"## Generation {gen}"]
		if top and top["score"] >= best["score"] + state["margin"]:
			audit.append(
				f"- new best {top['id']} ({top['part']}): {best['score']} -> {top['score']}"
			)
			best, state["stale"] = top, 0
		else:
			state["stale"] += 1
			audit.append(f"- no child beat {best['id']} ({best['score']}) by {state['margin']}")
		state["best_id"] = best["id"]
		if args.control:
			ctrl = {
				"id": f"ctrl-g{gen}",
				"gen": gen,
				"control": True,
				"parent": best["id"],
				"pack": as_pack(best),
			}
			runner.score(ctrl, list(TRAIN), args.seeds)
		stats = health(
			runner.history,
			gen,
			best,
			{k: state[k] for k in ("margin", "children", "focus")},
			rejected,
			args.max_calls,
		)
		audit.append(
			f"- control noise {stats['noise']}, rejected {rejected}, Jev errors {stats['jev_errors']}, "
			f"calls {stats['jev_calls_used']}/{args.max_calls}"
		)
		review = {"verdict": "continue"}
		if args.supervisor:
			review, lines = supervise(chat, runner, state, stats, entries)
			audit += lines
		if args.meta:
			audit += tune_meta(chat, state, runner.history)
		runner.save({k: v for k, v in state.items() if k != "banned"}, audit)
		if review["verdict"] == "stop" or state["stale"] >= args.patience:
			print(
				"stopping: "
				+ ("supervisor said stop" if review["verdict"] == "stop" else "no improvement")
			)
			break
	entries = {h["id"]: h for h in runner.history if not h.get("control")}
	best = entries.get(state["best_id"]) or max(entries.values(), key=lambda h: h["score"])
	confirm = [*TRAIN, *HOLDOUT]
	report = {
		name: runner.score(
			{**entry, "id": f"confirm-{name}"}, confirm, args.confirm_seeds, record=False
		)
		for name, entry in (("start", runner.history[0]), ("best", best))
	}
	(runner.dir / "best_pack.json").write_text(
		json.dumps(as_pack(best), indent=1), encoding="utf-8"
	)
	(runner.dir / "best.txt").write_text(as_pack(best)["instructions"], encoding="utf-8")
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
	parser.add_argument("--start", help="instructions text file or pack .json to start from")
	parser.add_argument("--generations", type=int, default=4)
	parser.add_argument("--children", type=int, default=3)
	parser.add_argument("--margin", type=float, default=4.0)
	parser.add_argument("--patience", type=int, default=3)
	parser.add_argument(
		"--max-calls", type=int, default=30000, help="Jev call budget (prompt mode)"
	)
	parser.add_argument("--control", action=argparse.BooleanOptionalAction, default=True)
	parser.add_argument("--supervisor", action=argparse.BooleanOptionalAction, default=True)
	parser.add_argument("--meta", action=argparse.BooleanOptionalAction, default=True)
	parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
	parser.add_argument("--confirm-seeds", type=int, nargs="+", default=[11, 12, 13])
	parser.add_argument("--interval", type=int, default=10)
	parser.add_argument("--intervals", type=int, nargs="+", default=[5, 10, 20])
	parser.add_argument("--include-direct", type=int, choices=[0, 1], default=1)
	parser.add_argument("--agents", type=int, default=8)
	parser.add_argument("--ticks", type=int, default=100)
	parser.add_argument("--model", default=DEFAULT_MODEL)
	parser.add_argument("--optimizer-model", default="claude-opus-5")
	parser.add_argument("--dry-run", action="store_true", help="fake Jev and fake Claude, free")
	return parser.parse_args()


def main() -> int:
	args = parse_args()
	runner = Runner(args)
	(prompt_mode if args.mode == "prompt" else decision_mode)(args, runner)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
