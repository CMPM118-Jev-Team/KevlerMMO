#!/usr/bin/env python3
"""Curate raw Jev-plan or yaofeng direct records into a balanced training set.

Two changes, both aimed at the action head:

1. Keep only the questions the chosen action actually determines, so the loss
   is not diluted by ``use_item``/``sell_price`` style questions whose label is
   an arbitrary default whenever the action is not that head.
2. Resample each action head to a target count, because the raw episode is 86%
   stay/move and the rare heads (use, buy, sell, attack) never get learned.
"""

# ruff: noqa: T201  (this is a CLI script; print is its output)
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

#: The questions ``llm_harness.questions.compose_action`` reads for each head.
RELEVANT = {
	"stay": ("action",),
	"move": ("action", "move_direction"),
	"attack": ("action", "attack_target", "attack_style"),
	"use": ("action", "use_item"),
	"destroy": ("action", "destroy_item"),
	"sell": ("action", "sell_item", "sell_price"),
	"buy": ("action", "buy_item"),
	"give": ("action", "give_item", "give_target"),
	"give_gold": ("action", "give_gold_target", "give_gold_amount"),
}

DEFAULT_TARGETS = {
	"stay": 4000,
	"move": 4000,
	"attack": 2000,
	"use": 1600,
	"sell": 1600,
	"buy": 1200,
	"give": 700,
	"destroy": 500,
	"give_gold": 300,
}

#: yaofeng plays the tasks (use/attack/move dominate), so its set keeps more of
#: those and only lifts the survival stay count.
YAOFENG_TARGETS = {
	"stay": 4000,
	"move": 6000,
	"attack": 4000,
	"use": 4000,
	"sell": 300,
	"buy": 300,
	"give": 300,
	"destroy": 800,
	"give_gold": 100,
}

PRESETS = {"jev": DEFAULT_TARGETS, "yaofeng": YAOFENG_TARGETS}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--in", dest="inputs", action="append", required=True)
	parser.add_argument("--out", required=True)
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--preset", choices=sorted(PRESETS), default="jev")
	return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	by_head: dict[str, list[dict]] = defaultdict(list)
	raw = Counter()
	for name in args.inputs:
		with Path(name).open(encoding="utf-8") as handle:
			for line in handle:
				record = json.loads(line)
				head = record["questions"]["action"]["label"]
				raw[head] += 1
				keep = RELEVANT.get(head)
				if keep is None:
					continue
				# A question is omitted when it has nothing to choose between, and
				# compose_action falls back to the only legal value, so a missing
				# question is fine: it just does not contribute a label.
				questions = {
					qid: record["questions"][qid] for qid in keep if qid in record["questions"]
				}
				by_head[head].append({"state": record["state"], "questions": questions})

	rng = random.Random(args.seed)
	out = Path(args.out)
	out.parent.mkdir(parents=True, exist_ok=True)
	written = Counter()
	with out.open("w", encoding="utf-8") as handle:
		for head, target in PRESETS[args.preset].items():
			pool = by_head.get(head, [])
			if not pool:
				print(f"warning: no records for head {head}", flush=True)
				continue
			if target <= len(pool):
				chosen = rng.sample(pool, target)
			else:
				# Repeat the pool evenly, then top up from a shuffle so no record
				# is over-represented relative to the others.
				repeats, extra = divmod(target, len(pool))
				chosen = pool * repeats + rng.sample(pool, extra)
				rng.shuffle(chosen)
			for record in chosen:
				handle.write(json.dumps(record, ensure_ascii=False) + "\n")
			written[head] = len(chosen)

	total = sum(written.values())
	print(f"raw heads {dict(raw.most_common())}", flush=True)
	print(f"written {dict(written.most_common())}", flush=True)
	shares = {head: round(count / total, 3) for head, count in written.items()}
	print(f"total {total}, shares {shares}", flush=True)
	print(f"out {out}", flush=True)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
