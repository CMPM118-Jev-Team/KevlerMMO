"""Movement inside the agent's 15x15 view: walking distances, the next step, stepping away.

Pure: reads only the ``Snapshot``. The agent is the centre tile; offsets are (row, col)
relative to it, the same convention as ``Entity.dr``/``Entity.dc``. Nothing outside the
view is known, so a target behind the edge counts as unreachable.
"""

from collections import deque

from llm_harness.constants import IMPASSABLE
from llm_harness.perception import DIRECTION_STEPS, MAP_RADIUS, MAP_WIDTH, Entity, Snapshot


def in_view(dr: int, dc: int) -> bool:
	return abs(dr) <= MAP_RADIUS and abs(dc) <= MAP_RADIUS


def material_at(tiles: tuple[int, ...], dr: int, dc: int) -> int:
	"""Material id of the tile at this offset; the offset must be in view."""
	return tiles[(dr + MAP_RADIUS) * MAP_WIDTH + dc + MAP_RADIUS]


def reachable(tiles: tuple[int, ...]) -> dict[tuple[int, int], int]:
	"""Steps from the agent to every tile it can walk to without leaving the view."""
	return _walk(tiles)[0]


def first_step(snapshot: Snapshot, goal: tuple[int, int]) -> str | None:
	"""The first move of a shortest walk to ``goal``, if that move is legal now.

	None when the goal is the agent's own tile, cannot be reached in view, or the first
	step is not on the menu (for example another entity stands there).
	"""
	direction = _walk(snapshot.tiles)[1].get(goal)
	legal = {option.option_id for option in snapshot.options}
	return direction if f"move:{direction}" in legal else None


def _walk(tiles: tuple[int, ...]) -> tuple[dict, dict]:
	"""Breadth-first walk from the agent: steps to each tile, and the first move towards it."""
	steps, first = {(0, 0): 0}, {(0, 0): None}
	queue = deque([(0, 0)])
	while queue:
		here = queue.popleft()
		for direction, (dr, dc) in DIRECTION_STEPS.items():
			nxt = (here[0] + dr, here[1] + dc)
			if nxt in steps or not in_view(*nxt) or material_at(tiles, *nxt) in IMPASSABLE:
				continue
			steps[nxt] = steps[here] + 1
			first[nxt] = first[here] or direction
			queue.append(nxt)
	return steps, first


def step_away(snapshot: Snapshot, threat: Entity) -> str | None:
	"""The legal move that puts the most distance between the agent and ``threat``.

	None when every legal move keeps it as close or brings it closer (cornered).
	"""
	best, best_distance = None, threat.distance
	for option in snapshot.options:
		if option.head != "Move" or option.option_id == "move:stay":
			continue
		direction = option.option_id.split(":")[1]
		drow, dcol = DIRECTION_STEPS[direction]
		distance = max(abs(threat.dr - drow), abs(threat.dc - dcol))
		if distance > best_distance:
			best, best_distance = direction, distance
	return best
