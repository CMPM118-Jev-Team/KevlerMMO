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
	describe_item,
	describe_listing,
	offset_text,
	usable_items,
)

FLEE_RADIUS = C.ATTACK_REACH  # a creature this close can already hit the agent
MAX_TARGETS = 3  # attack plans for the nearest creatures only

# plan id -> (material, used from a neighbouring tile, description start)
PLACES = {
	"drink": (C.WATER, True, f"Drink at water, refilling water to {C.RESOURCE_MAX}"),
	"forage": (C.FOLIAGE, False, f"Forage foliage, refilling food to {C.RESOURCE_MAX}"),
	"fish": (C.FISH, True, "Fish for a ration to eat later"),
	"herb": (C.HERB, False, "Gather herbs for a potion to drink later"),
	"ore": (C.ORE, False, "Mine ore for a whetstone"),
	"tree": (C.TREE, False, "Chop a tree for arrows"),
	"crystal": (C.CRYSTAL, False, "Mine crystal for runes"),
}
USE_VERBS = {RATION: "Eat", POTION: "Drink"}  # anything else is equipped
USE_EFFECTS = {RATION: "+{n} food and +{n} water", POTION: "+{n} health"}
ONE_TICK = ("use", "trade")  # plan kinds that are a single action

PLAN_QUESTION = "plan"
WAIT = "stay"  # the answer that keeps the agent where it is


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
	"""Every plan open to the agent now: gathering, attacking, fleeing, using an item,
	and trading or giving (selling, buying, giving items or gold, destroying an item)."""
	steps = reachable(snapshot.tiles)
	out = [p for p in (_place(snapshot.tiles, steps, pid) for pid in PLACES) if p]
	npcs = [e for e in snapshot.entities if e.kind == "npc"]
	out += [p for p in (_attack(steps, e) for e in npcs[:MAX_TARGETS]) if p]
	close = [e for e in npcs if e.distance <= FLEE_RADIUS]  # nearest first, from the adapter
	if close and step_away(snapshot, close[0]):
		until = f"step away until no creature is within {FLEE_RADIUS} tiles"
		out.append(Plan("flee", "flee", f"Flee from the {describe_entity(close[0])}: {until}", 0))
	return (*out, *_uses(snapshot), *_trades(snapshot))


def plan_question(menu: tuple[Plan, ...]) -> dict:
	"""The System One choice between these plans, plus waiting where the agent is."""
	return {
		"type": "choice",
		"instructions": (
			"Which plan should `you` follow? It continues over the next ticks until it is "
			"done, `you` take damage, or a while passes; `plan.asked_because` says why "
			"`you` are asked now. "
			f"`you.food` and `you.water` (max {C.RESOURCE_MAX}) each drop by {C.FOOD_LOSS} every tick; "
			f"at 0, `you` lose {C.STARVE_DAMAGE} health per tick for each. Health regenerates "
			f"{C.REGEN_PER_TICK} per tick while both are above {C.REGEN_ABOVE}. Nothing is eaten, "
			"drunk or fled automatically: only the plan `you` pick happens. "
			"Pick what best advances `task.text` while keeping `you` alive."
		),
		"criteria": {
			**{p.plan_id: p.desc for p in menu},
			WAIT: "Wait here until something changes",
		},
	}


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
		if item.name in USE_EFFECTS:
			desc += ": " + USE_EFFECTS[item.name].format(n=C.consumable_restore(item.level))
		out.append(Plan(f"use:{item.slot}", "use", desc, 0))
	return out


def _trades(snapshot: Snapshot) -> list[Plan]:
	"""One plan per legal market, give and destroy option; each is a single action."""
	items = {item.slot: describe_item(item) for item in snapshot.inventory}
	listings = {row.index: describe_listing(row) for row in snapshot.market}
	people = {e.index: describe_entity(e) for e in snapshot.entities}
	out = []
	for option in snapshot.options:
		parts = option.option_id.split(":")
		if option.head == "Sell":
			desc = f"Sell the {items.get(int(parts[1]))} for {parts[2]} gold"
		elif option.head == "Buy":
			desc = f"Buy the {listings.get(int(parts[1]))}"
		elif option.head == "Give":
			desc = f"Give the {items.get(int(parts[1]))} to the {people.get(int(parts[2]))}"
		elif option.head == "GiveGold":
			desc = f"Give {parts[2]} gold to the {people.get(int(parts[1]))}"
		elif option.head == "Destroy":
			desc = f"Destroy the {items.get(int(parts[1]))}"
		else:
			continue
		out.append(Plan(option.option_id, "trade", desc, 0))
	return out
