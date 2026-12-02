"""Larger-scale choices for an agent: plans that may take several ticks, not single actions.

Pure: built from a ``perception.Snapshot`` alone. A plan names a goal ("the nearest
water"), not fixed coordinates, so whatever carries it out can find the target again in
each new snapshot. Only the 15x15 view counts; nothing is remembered between ticks.

Neural MMO harvests automatically: an agent gathers by standing on a resource tile, or
next to water and fishing spots. So "go to the right tile" is the whole of a gathering plan.
"""

from dataclasses import dataclass

from llm_harness import constants as C
from llm_harness.paths import in_view, material_at, reachable, step_away
from llm_harness.perception import (
	DIRECTION_STEPS,
	POTION,
	RATION,
	Snapshot,
	describe_entity,
	offset_text,
	usable_items,
)

FLEE_RADIUS = C.ATTACK_REACH  # a creature this close can already hit the agent
MAX_TARGETS = 3  # attack plans for the nearest creatures only

# plan id -> (material, used from a neighbouring tile, description start)
PLACES = {
	"drink": (C.WATER, True, "Drink at water"),
	"forage": (C.FOLIAGE, False, "Forage foliage for food"),
	"fish": (C.FISH, True, "Fish for a ration"),
	"herb": (C.HERB, False, "Gather herbs for a potion"),
	"ore": (C.ORE, False, "Mine ore for a whetstone"),
	"tree": (C.TREE, False, "Chop a tree for arrows"),
	"crystal": (C.CRYSTAL, False, "Mine crystal for runes"),
}
USE_VERBS = {RATION: "Eat", POTION: "Drink"}  # anything else is equipped


@dataclass(frozen=True)
class Plan:
	"""One choice. ``steps`` is the walk to where it acts, 0 when the agent is there;
	``target`` is that tile, as an offset from the agent."""

	plan_id: str
	kind: str
	desc: str
	steps: int
	target: tuple[int, int] = (0, 0)


def plans(snapshot: Snapshot) -> tuple[Plan, ...]:
	"""Every plan open to the agent now: gathering, attacking, fleeing, using an item."""
	steps = reachable(snapshot.tiles)
	out = [p for p in (_place(snapshot.tiles, steps, pid) for pid in PLACES) if p]
	npcs = [e for e in snapshot.entities if e.kind == "npc"]
	out += [p for p in (_attack(steps, e) for e in npcs[:MAX_TARGETS]) if p]
	close = [e for e in npcs if e.distance <= FLEE_RADIUS]  # nearest first, from the adapter
	if close and step_away(snapshot, close[0]):
		out.append(Plan("flee", "flee", f"Flee from the {describe_entity(close[0])}", 0))
	return (*out, *_uses(snapshot))


def _steps(n: int) -> str:
	return f"{n} step" if n == 1 else f"{n} steps"


def _place(tiles, steps: dict, plan_id: str) -> Plan | None:
	"""The nearest reachable tile to gather from, if any."""
	material, beside, text = PLACES[plan_id]

	def usable(spot: tuple[int, int]) -> bool:
		if not beside:
			return material_at(tiles, *spot) == material
		near = ((spot[0] + dr, spot[1] + dc) for dr, dc in DIRECTION_STEPS.values())
		return any(in_view(*n) and material_at(tiles, *n) == material for n in near)

	spots = sorted((n, spot) for spot, n in steps.items() if usable(spot))
	if not spots:
		return None
	n, (dr, dc) = spots[0]
	return Plan(plan_id, plan_id, f"{text}: {_steps(n)}, {offset_text(dr, dc)}", n, (dr, dc))


def _attack(steps: dict, npc) -> Plan | None:
	"""Walk into attack reach of this creature, then fight it."""
	in_reach = sorted(
		(n, spot)
		for spot, n in steps.items()
		if max(abs(spot[0] - npc.dr), abs(spot[1] - npc.dc)) <= C.ATTACK_REACH
	)
	if not in_reach:
		return None
	n, spot = in_reach[0]
	desc = f"Attack the {describe_entity(npc)}: {_steps(n)}"
	return Plan(f"attack:{npc.entity_id}", "attack", desc, n, spot)


def _uses(snapshot: Snapshot) -> list[Plan]:
	"""Eat, drink or equip an inventory item, where the menu allows its Use."""
	out = []
	for item in usable_items(snapshot):
		if item.equipped:
			continue  # using an equipped item takes it off
		verb = USE_VERBS.get(item.name, "Equip")
		desc = f"{verb} the {item.name} level {item.level}"
		out.append(Plan(f"use:{item.slot}", "use", desc, 0))
	return out
