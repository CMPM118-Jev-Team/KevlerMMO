#!/usr/bin/env python3
"""Measure plan/follow-up exact-match accuracy of a packaged Kev server on recorded requests."""

# ruff: noqa: E402, T201  (CLI script: sys.path first, print output)
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from llm_harness.systemone import SystemOneClient, SystemOneError
from training.pipeline import read_jsonl


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--data", required=True)
	parser.add_argument("--url", default="http://127.0.0.1:8008")
	parser.add_argument("--workers", type=int, default=64)
	parser.add_argument("--limit", type=int, default=0)
	parser.add_argument("--out", default="")
	return parser.parse_args(argv)


def family(task: str) -> str:
	"""Rough task family for accuracy breakdown."""
	text = task.lower()
	if "market" in text or "gold" in text or text.startswith(("buy ", "list ", "sell ")):
		return "market"
	if "skill" in text or "land a hit" in text or "land " in text or "defeat" in text:
		return "combat_skill"
	if "see a" in text or "flee" in text:
		return "explore"
	if "stay alive" in text:
		return "survival"
	if "eat " in text or "drink " in text:
		return "consume"
	if "harvest" in text or "equip" in text or "have " in text:
		return "item"
	return "other"


def score(client: SystemOneClient, record: dict) -> dict:
	"""Ask the server only the questions the record carries, then compare labels."""
	questions = record["questions"]
	asked = {
		qid: {k: v for k, v in question.items() if k in ("type", "instructions", "criteria")}
		for qid, question in questions.items()
	}
	try:
		response = client.system_one(record["state"], asked)
	except SystemOneError as exc:
		return {"error": str(exc), "task": record["state"].get("task", {}).get("text", "")}
	row = {
		"task": record["state"].get("task", {}).get("text", ""),
		"tick": record["state"].get("tick"),
		"plan": questions["plan"]["label"],
		"plan_choice": response.choice("plan"),
		"plan_conf": response.confidence("plan"),
		"follow": {},
	}
	for qid, question in questions.items():
		if qid == "plan":
			continue
		row["follow"][qid] = {
			"label": question["label"],
			"choice": response.choice(qid),
			"conf": response.confidence(qid),
		}
	return row


def summarize(rows: list[dict], results: list[dict], wall: float) -> dict:
	"""Aggregate plan/follow accuracy and breakdowns over non-error results."""
	errors = [row for row in results if "error" in row]
	good = [row for row in results if "error" not in row]
	plan_ok = sum(row["plan"] == row["plan_choice"] for row in good)
	follow_total = sum(len(row["follow"]) for row in good)
	follow_ok = sum(
		item["label"] == item["choice"] for row in good for item in row["follow"].values()
	)
	by_family: dict[str, list[int]] = {}
	for row in good:
		bucket = by_family.setdefault(family(row["task"]), [0, 0])
		bucket[0] += row["plan"] == row["plan_choice"]
		bucket[1] += 1
	by_plan: dict[str, list[int]] = {}
	for row in good:
		bucket = by_plan.setdefault(row["plan"].split(":")[0], [0, 0])
		bucket[0] += row["plan"] == row["plan_choice"]
		bucket[1] += 1
	return {
		"records": len(rows),
		"errors": len(errors),
		"wall_s": round(wall, 1),
		"plan_acc": round(plan_ok / max(1, len(good)), 4),
		"follow_acc": round(follow_ok / max(1, follow_total), 4),
		"follow_n": follow_total,
		"mean_plan_conf": round(
			sum(row["plan_conf"] or 0.0 for row in good) / max(1, len(good)), 4
		),
		"by_family": {
			key: [value[0], value[1], round(value[0] / value[1], 3)]
			for key, value in sorted(by_family.items())
		},
		"by_plan": {
			key: [value[0], value[1], round(value[0] / value[1], 3)]
			for key, value in sorted(by_plan.items(), key=lambda kv: -kv[1][1])[:20]
		},
	}


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	rows = list(read_jsonl(args.data))
	if args.limit:
		rows = rows[: args.limit]
	client = SystemOneClient("local", base_url=args.url, model="kev-latest")
	started = time.perf_counter()
	with ThreadPoolExecutor(max_workers=args.workers) as pool:
		results = list(pool.map(lambda record: score(client, record), rows))
	wall = time.perf_counter() - started
	summary = summarize(rows, results, wall)
	print(json.dumps(summary, indent=2))
	if args.out:
		Path(args.out).write_text(
			json.dumps({"summary": summary, "results": results}, indent=1), encoding="utf-8"
		)
	errors = [row for row in results if "error" in row]
	if errors[:3]:
		print("sample errors", errors[:3])
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
