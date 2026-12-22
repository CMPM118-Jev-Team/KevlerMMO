#!/usr/bin/env python3
"""Add ``you.tile`` to saved Jev-plan records, without asking Jev again.

``render_map`` hides the tile under the agent as ``@``, so the recorded
training states never say whether the agent stood on foliage. That is the one
bit the plan runner reads from the raw observation and the direct state does
not carry, and it is what makes the teacher's low-food ``stay`` label
unlearnable.

The tile is recoverable from the recorded trajectory itself: whenever the agent
later (or earlier) stands somewhere else, its map window shows the tile it used
to occupy. Positions are reconstructed from the recorded ``Move`` directions,
and each record takes the reading from the closest tick that reveals it.
"""

# ruff: noqa: E402, T201  (CLI script: sys.path first, print output)
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from llm_harness.perception import DIRECTION_STEPS, MAP_RADIUS, MAP_WIDTH

STAY = 4
SEARCH = 200  # ticks each way to look for a reading; beyond this terrain has changed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--in", dest="inputs", action="append", required=True)
	parser.add_argument("--out", required=True)
	return parser.parse_args(argv)


def cell(rows: list[str], row: int, col: int) -> str:
	if row < 0 or row >= MAP_WIDTH or col < 0 or col >= MAP_WIDTH:
		return " "
	line = rows[row]
	return line[col] if col < len(line) else " "


def step(record: dict) -> tuple[int, int]:
	"""Where the agent moved given the action this record took."""
	labels = {qid: q.get("label") for qid, q in record["questions"].items()}
	if labels.get("action") != "move":
		return (0, 0)
	direction = labels.get("move_direction")
	if direction is None or direction == "stay":
		return (0, 0)
	return DIRECTION_STEPS[direction]


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	records: list[dict] = []
	for name in args.inputs:
		with Path(name).open(encoding="utf-8") as handle:
			records.extend(json.loads(line) for line in handle)

	# Episode boundaries are a tick reset; within one, records are (tick, agent).
	trajectories: dict[tuple[int, int], list[int]] = defaultdict(list)
	episode = 0
	last_tick = -1
	for index, record in enumerate(records):
		tick = record["state"]["tick"]
		if tick < last_tick:
			episode += 1
		last_tick = tick
		trajectories[(episode, record["state"]["you"]["agent_id"])].append(index)

	found = Counter()
	unknown = 0
	gaps = Counter()
	for indices in trajectories.values():
		indices.sort(key=lambda i: records[i]["state"]["tick"])
		positions = []
		row = col = 0
		prev_tick = None
		for index in indices:
			tick = records[index]["state"]["tick"]
			if prev_tick is not None and tick != prev_tick + 1:
				gaps[tick - prev_tick] += 1
			positions.append((row, col))
			dr, dc = step(records[index])
			row, col = row + dr, col + dc
			prev_tick = tick

		for slot, index in enumerate(indices):
			row, col = positions[slot]
			glyph = None
			for distance in range(1, SEARCH + 1):
				for other in (slot + distance, slot - distance):
					if not 0 <= other < len(indices):
						continue
					o_row, o_col = positions[other]
					dr, dc = row - o_row, col - o_col
					if abs(dr) > MAP_RADIUS or abs(dc) > MAP_RADIUS or (dr == 0 and dc == 0):
						continue
					candidate = cell(
						records[indices[other]]["state"]["map"]["rows"],
						MAP_RADIUS + dr,
						MAP_RADIUS + dc,
					)
					if candidate != "@":
						glyph = candidate
						break
				if glyph is not None:
					break
			if glyph is None:
				records[index]["state"]["you"]["tile"] = "?"
				unknown += 1
			else:
				records[index]["state"]["you"]["tile"] = glyph
				found[glyph] += 1

	out = Path(args.out)
	out.parent.mkdir(parents=True, exist_ok=True)
	with out.open("w", encoding="utf-8") as handle:
		for record in records:
			handle.write(json.dumps(record, ensure_ascii=False) + "\n")

	total = len(records)
	print(f"records {total}, unknown {unknown} ({unknown / total:.1%})", flush=True)
	print(f"tiles {dict(found.most_common())}", flush=True)
	if gaps:
		print(f"tick gaps (count by gap size): {dict(gaps.most_common(10))}", flush=True)
	print(f"out {out}", flush=True)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
