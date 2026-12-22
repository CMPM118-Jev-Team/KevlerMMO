#!/usr/bin/env python3
"""Convert old-format Jev plan records to the compact map state representation.

Old records store ``state.map`` as a ``{radius, legend, rows}`` dict with an
ambiguous glyph alphabet (``~`` was both water and ocean, ``F`` both fragment
and fish). Rebuild the tile window and re-render ``state["map"]`` with
``perception.render_map_state``, and map ``state.you.tile`` to the new glyph.
The prediction targets and weights are kept unchanged.
"""

# ruff: noqa: E402, T201  (CLI script: sys.path first, print output)
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from llm_harness import constants as C
from llm_harness.perception import GLYPHS, MAP_WIDTH, render_map_state

# Old glyph alphabet -> material id. ``~`` becomes water and ``F`` becomes fish,
# the majority readings of their collisions on real maps.
OLD_GLYPHS = {
	" ": C.VOID,
	"~": C.WATER,
	".": C.GRASS,
	"%": C.SCRUB,
	"f": C.FOLIAGE,
	"#": C.STONE,
	"s": C.SLAG,
	"o": C.ORE,
	"u": C.STUMP,
	"T": C.TREE,
	"F": C.FISH,
	"C": C.CRYSTAL,
	"w": C.WEEDS,
	"h": C.HERB,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--input", required=True)
	parser.add_argument("--out", required=True)
	return parser.parse_args(argv)


def convert_state(state: dict) -> dict:
	map_state = state["map"]
	if not isinstance(map_state, dict) or "rows" not in map_state:
		raise ValueError("record already uses the new map representation")
	rows = map_state["rows"]
	if len(rows) != MAP_WIDTH:
		raise ValueError(f"expected {MAP_WIDTH} map rows, got {len(rows)}")
	center = state["you"].get("tile", ".")
	tiles: list[int] = []
	for row, line in enumerate(rows):
		if len(line) != MAP_WIDTH:
			raise ValueError(f"row {row} has length {len(line)}, expected {MAP_WIDTH}")
		for glyph in line:
			if glyph == "@":
				tiles.append(OLD_GLYPHS.get(center, C.GRASS))
			elif glyph in OLD_GLYPHS:
				tiles.append(OLD_GLYPHS[glyph])
			else:
				tiles.append(-1)  # unknown: renders as "?"
	out = dict(state)
	out["map"] = render_map_state(tuple(tiles))
	if center in OLD_GLYPHS:
		tile_glyph = GLYPHS[OLD_GLYPHS[center]]
	elif center == "@":
		tile_glyph = "@"
	else:
		tile_glyph = "?"
	out["you"] = {**state["you"], "tile": tile_glyph}
	return out


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	src = Path(args.input)
	dst = Path(args.out)
	dst.parent.mkdir(parents=True, exist_ok=True)
	rows = 0
	skipped = 0
	plans: Counter = Counter()
	with src.open(encoding="utf-8") as fh, dst.open("w", encoding="utf-8") as out_fh:
		for line in fh:
			if not line.strip():
				continue
			record = json.loads(line)
			try:
				record["state"] = convert_state(record["state"])
			except ValueError:
				skipped += 1
				continue
			plans[record.get("plan", "?")] += 1
			out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
			rows += 1
	print(f"wrote {rows} records to {dst}; skipped {skipped}; plans {dict(plans.most_common(8))}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
