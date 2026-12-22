#!/usr/bin/env python3
"""Build a cleaned v10 plan-decision training file from existing datasets.

Keep the plan question plus only the follow-up questions that belong to the
chosen trade group. Jev's request includes follow-ups for every trade group
available in the menu, but only the chosen group's answers matter; labels on
the others are arbitrary defaults and were ~2/3 of the r11 loss.
"""

# ruff: noqa: E402, T201  (CLI script: sys.path first, print output)
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from training.pipeline import clean_records, read_jsonl, split_records, write_jsonl


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--inputs", nargs="+", required=True)
	parser.add_argument("--out", required=True)
	parser.add_argument("--seed", type=int, default=13)
	parser.add_argument("--splits-dir", default="", help="optional dir for train/val/rest")
	parser.add_argument("--train", type=int, default=30000)
	parser.add_argument("--val", type=int, default=2000)
	return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	records = []
	for path in args.inputs:
		cleaned, stats = clean_records(read_jsonl(path))
		print(
			f"{path}: kept {len(cleaned)} "
			f"(dups {stats['dups']}, bad {stats['bad']}, "
			f"questions kept {stats['kept_q']}, dropped {stats['dropped_q']})",
			flush=True,
		)
		records.extend(cleaned)

	random.Random(args.seed).shuffle(records)
	written = write_jsonl(args.out, records)
	labels = Counter(record["questions"]["plan"]["label"].split(":")[0] for record in records)
	print(f"wrote {written} cleaned records to {args.out}", flush=True)
	print(f"labels {labels.most_common(20)}", flush=True)

	if args.splits_dir:
		splits = split_records(records, args.train, args.val)
		out_dir = Path(args.splits_dir)
		for name, rows in splits.items():
			path = out_dir / f"jev-plan-v10-{name}-clean.jsonl"
			write_jsonl(path, rows)
			print(f"wrote {len(rows)} {name} records to {path}", flush=True)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
