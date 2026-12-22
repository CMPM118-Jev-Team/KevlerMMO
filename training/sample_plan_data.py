#!/usr/bin/env python3
"""Mix sampled plan datasets or weighted-sample plan decisions.

``mix`` takes ``path[:count]`` slices from multiple files and shuffles them.
``weighted`` draws ``--size`` ``state``/``questions`` training records with
probability proportional to each decision's ``weight`` (agent-ticks governed).
"""

# ruff: noqa: T201  (CLI script: print is its output)
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np


def mix_lines(inputs: list[str]) -> list[str]:
	"""Take the first ``count`` lines of each ``path[:count]`` input."""
	lines: list[str] = []
	for spec in inputs:
		path, _, count = spec.partition(":")
		rows = [row for row in Path(path).read_text(encoding="utf-8").splitlines() if row.strip()]
		limit = int(count) if count else len(rows)
		if len(rows) < limit:
			raise ValueError(f"{path} has {len(rows)} rows, need {limit}")
		lines.extend(rows[:limit])
	return lines


def weighted_sample(rows: list[dict], size: int, seed: int = 1) -> list[int]:
	"""Draw ``size`` row indices with replacement, proportional to ``weight``."""
	if not rows:
		raise ValueError("no plan decisions")
	weights = np.asarray([row["weight"] for row in rows], dtype=np.float64)
	rng = np.random.default_rng(seed)
	drawn = rng.choice(len(rows), size=size, replace=True, p=weights / weights.sum())
	rng.shuffle(drawn)
	return [int(index) for index in drawn]


def _add_mix_args(parser: argparse.ArgumentParser) -> None:
	parser.add_argument("--input", action="append", required=True, help="path[:count]")
	parser.add_argument("--out", required=True)
	parser.add_argument("--seed", type=int, default=1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	sub = parser.add_subparsers(dest="mode", required=True)
	_add_mix_args(sub.add_parser("mix", help="merge datasets at a chosen ratio"))
	weighted = sub.add_parser("weighted", help="sample decisions by duration weight")
	weighted.add_argument("--input", required=True)
	weighted.add_argument("--out", required=True)
	weighted.add_argument("--size", type=int, default=20000)
	weighted.add_argument("--seed", type=int, default=1)
	return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	out = Path(args.out)
	if args.mode == "mix":
		records = mix_lines(args.input)
		random.Random(args.seed).shuffle(records)
		out.parent.mkdir(parents=True, exist_ok=True)
		out.write_text("\n".join(records) + "\n", encoding="utf-8")
		print(f"wrote {len(records)} mixed records to {out}", flush=True)
		return 0

	rows = [
		json.loads(line)
		for line in Path(args.input).read_text(encoding="utf-8").splitlines()
		if line.strip()
	]
	drawn = weighted_sample(rows, args.size, args.seed)
	out.parent.mkdir(parents=True, exist_ok=True)
	with out.open("w", encoding="utf-8") as handle:
		for index in drawn:
			row = rows[index]
			record = {"state": row["state"], "questions": row["questions"]}
			handle.write(json.dumps(record, ensure_ascii=False) + "\n")
	heads = Counter(rows[index]["plan"].split(":")[0] for index in drawn)
	print(f"wrote {len(drawn)} weighted records to {out}", flush=True)
	print(f"sampled heads {dict(heads.most_common(12))}", flush=True)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
