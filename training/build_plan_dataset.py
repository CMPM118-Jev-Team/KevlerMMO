#!/usr/bin/env python3
"""Build a plan-level training set from the recorded Jev plan decisions.

The older direct sets expanded a Jev plan into the per-tick actions the plan
executor took. Here the unit is the decision itself: every logged model call
keeps its plan question and the chosen plan id, and carries the duration of
the plan as its weight (the number of agent-ticks it governed) instead of
being repeated into per-tick action records.

Only existing logs are read (``runs/systemone-*.jsonl`` and
``runs/bench-*-off.jsonl``); no API call is made. The plan mode drops
``state.legal`` and the logs predate ``state.your_sales``, so the state is
normalised to the current plan prompt before saving.
"""

# ruff: noqa: T201  (CLI script: print is its output)
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

JEV_MODEL = "jev-1.14.0"
DEFAULT_RUNS = REPO_ROOT / "runs"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--runs", default=str(DEFAULT_RUNS), help="directory with the JSONL logs")
	parser.add_argument("--out", required=True)
	parser.add_argument("--size", type=int, default=20000, help="weighted sample size")
	parser.add_argument("--seed", type=int, default=1)
	return parser.parse_args(argv)


def _weighted_choice(weights: list[int], size: int, seed: int) -> list[int]:
	"""Draw ``size`` indices with replacement, probability proportional to ``weights``."""
	import numpy as np

	total = sum(weights)
	rng = np.random.default_rng(seed)
	drawn = rng.choice(len(weights), size=size, replace=True, p=np.asarray(weights) / total)
	return drawn.tolist()


def _plan_rows(path: Path) -> list[dict]:
	rows: list[dict] = []
	with path.open(encoding="utf-8") as handle:
		for line in handle:
			try:
				record = json.loads(line)
			except json.JSONDecodeError:
				continue
			if record.get("decision_strategy") == "plan":
				rows.append(record)
	return rows


def _segments(rows: list[dict]) -> list[list[dict]]:
	"""Split one log into episodes, a tick reset marking a new episode."""
	segments: list[list[dict]] = []
	current: list[dict] = []
	last_tick = -1
	for record in rows:
		tick = record.get("tick", 0)
		if tick < last_tick:
			segments.append(current)
			current = []
		last_tick = tick
		current.append(record)
	if current:
		segments.append(current)
	return segments


def _valid_decision(record: dict) -> bool:
	questions = record.get("questions")
	state = record.get("state")
	return (
		record.get("source") == "model"
		and record.get("model") == JEV_MODEL
		and record.get("strategy") == "full-json"
		and record.get("error") is None
		and isinstance(state, dict)
		and isinstance(questions, dict)
		and set(questions) == {"plan"}
		and record.get("plan") in questions["plan"].get("criteria", {})
	)


def _normalise_state(state: dict) -> dict:
	"""Match the current plan-mode state: no ``legal``, ``your_sales`` present."""
	out = {key: value for key, value in state.items() if key != "legal"}
	out.setdefault("your_sales", [])
	return out


def collect_decisions(runs_dir: Path) -> list[dict]:
	"""Every valid Jev plan decision with its duration weight."""
	decisions: list[dict] = []
	skipped = 0
	files = sorted(runs_dir.glob("systemone-*.jsonl")) + sorted(runs_dir.glob("bench-*-off.jsonl"))
	for path in files:
		rows = _plan_rows(path)
		if not rows:
			continue
		for episode in _segments(rows):
			by_agent: dict[int, list[dict]] = defaultdict(list)
			for record in episode:
				by_agent[record.get("agent")].append(record)
			for sequence in by_agent.values():
				last: dict | None = None
				count = 0
				pending: list[tuple[dict, int]] = []
				for record in sequence:
					if record.get("source") == "model":
						if not _valid_decision(record):
							skipped += 1
							continue
						if last is not None:
							pending.append((last, count))
						last = record
						count = 1
					elif last is not None:
						count += 1
				if last is not None:
					pending.append((last, count))
				for record, duration in pending:
					decisions.append({"record": record, "weight": duration})
	print(f"files {len(files)}: decisions {len(decisions)}, skipped invalid {skipped}", flush=True)
	return decisions


def _training_record(record: dict) -> dict:
	question = dict(record["questions"]["plan"])
	question["label"] = record["plan"]
	return {
		"state": _normalise_state(record["state"]),
		"questions": {"plan": question},
	}


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	decisions = collect_decisions(Path(args.runs))
	if not decisions:
		raise SystemExit("no plan decisions found")
	weights = [item["weight"] for item in decisions]
	by_plan = Counter()
	weight_by_plan = Counter()
	for item in decisions:
		label = item["record"]["plan"]
		by_plan[label] += 1
		weight_by_plan[label] += item["weight"]
	print(f"decisions {len(decisions)}, total duration weight {sum(weights)}", flush=True)
	for label, count in sorted(by_plan.items(), key=lambda kv: -weight_by_plan[kv[0]])[:12]:
		print(f"  {label:16s} n={count:6d} weight={weight_by_plan[label]:6d}", flush=True)

	random.seed(args.seed)
	drawn = _weighted_choice(weights, args.size, args.seed)
	random.shuffle(drawn)
	sampled = Counter(decisions[i]["record"]["plan"] for i in drawn)
	out = Path(args.out)
	out.parent.mkdir(parents=True, exist_ok=True)
	with out.open("w", encoding="utf-8") as handle:
		for index in drawn:
			record = _training_record(decisions[index]["record"])
			handle.write(json.dumps(record, ensure_ascii=False) + "\n")
	print(f"wrote {len(drawn)} weighted records to {out}", flush=True)
	print(f"sampled heads {dict(sampled.most_common(12))}", flush=True)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
