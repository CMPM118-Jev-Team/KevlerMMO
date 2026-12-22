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

SELL_PRICE = "sell_price"
SELL_PRICE_GUIDANCE = (
	"`your_sales` counts how your earlier listings at each price went. If an item went "
	"unsold at a price, ask for less than that price; if it sold, ask for the same or a "
	"little more. 1 gold is the lowest possible price."
)

# trade plan ids are "<type>:<detail>[:<detail>]": the plan-question text for the type, and
# the follow-up question (name, text) for each detail
TRADES = {
	"sell": (
		f"List an item for sale (it sells only if someone buys it within {C.LISTING_TICKS} ticks)",
		(
			("sell_item", "Which item should `you` sell?"),
			(SELL_PRICE, f"For how much gold? {SELL_PRICE_GUIDANCE}"),
		),
	),
	"buy": (
		"Buy an item from the market (a listing's price covers its whole `quantity`)",
		(("buy_listing", "Which listing should `you` buy?"),),
	),
	"give": (
		"Give an item to someone",
		(("give_item", "Which item should `you` give?"), ("give_to", "Who should get it?")),
	),
	"give_gold": (
		"Give gold to someone",
		(
			("give_gold_to", "Who should `you` give gold to?"),
			("give_gold_amount", "How much gold?"),
		),
	),
	"destroy": (
		"Destroy an item",
		(("destroy_item", "Which item should `you` destroy?"),),
	),
}


@dataclass(frozen=True)
class Plan:
	"""One choice. ``steps`` is the walk to where it acts, 0 when the agent is there;
	``target`` is that tile, as an offset from the agent; ``labels`` names a trade's details."""

	plan_id: str
	kind: str
	desc: str
	steps: int
	target: tuple[int, int] = (0, 0)
	labels: tuple[str, ...] = ()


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


def plan_questions(menu: tuple[Plan, ...]) -> dict[str, dict]:
	"""The plan question, plus a follow-up for each trade detail with two or more answers.

	Two or more trades of one type ("sell") are a single entry in the plan question; which
	item, price or person is asked in the same request. System One rejects a choice with
	one criterion, so a detail with one possible value is not asked: ``resolve_plan`` fills
	it in.
	"""
	groups = _trade_groups(menu)
	criteria = {p.plan_id: p.desc for p in menu if p.plan_id.split(":")[0] not in groups}
	criteria |= {g: f"{TRADES[g][0]}; the details are asked separately" for g in groups}
	questions = {
		PLAN_QUESTION: {
			"type": "choice",
			"instructions": (
				"Which plan should `you` follow? It continues over the next ticks until it is "
				"done, `you` take damage, or a while passes; `plan.asked_because` says why "
				"`you` are asked now. "
				f"`you.food` and `you.water` (max {C.RESOURCE_MAX}) each drop by {C.FOOD_LOSS} "
				f"every tick; at 0, `you` lose {C.STARVE_DAMAGE} health per tick for each. "
				f"Health regenerates {C.REGEN_PER_TICK} per tick while both are above "
				f"{C.REGEN_ABOVE}. Pick what best advances `task.text` while keeping `you` alive. "
				"Once `task.complete` is true the task gives no more reward; then focus on "
				"staying alive."
			),
			"criteria": {**criteria, WAIT: "Wait here until something changes"},
		}
	}
	for group, members in groups.items():
		for i, (name, text) in enumerate(TRADES[group][1], start=1):
			answers: dict[str, dict[str, str]] = {}
			for p in members:
				criteria = answers.setdefault(_question(name, p), {})
				criteria[p.plan_id.split(":")[i]] = p.labels[i - 1]
			questions |= {
				question: {"type": "choice", "instructions": text, "criteria": criteria}
				for question, criteria in answers.items()
				if len(criteria) > 1
			}
	return questions


def resolve_plan(answers: dict[str, str | None], menu: tuple[Plan, ...]) -> str | None:
	"""The plan id the answers pick, or None when they do not make an offered plan.
	``answers`` has every question that was asked, with None for one left unanswered."""
	choice = answers.get(PLAN_QUESTION)
	members = _trade_groups(menu).get(choice)
	if members is None:
		return choice if choice == WAIT or choice in {p.plan_id for p in menu} else None
	for plan in members:
		details = zip(TRADES[choice][1], plan.plan_id.split(":")[1:], strict=True)
		if all(answers.get(_question(name, plan), part) == part for (name, _), part in details):
			return plan.plan_id
	return None


def _trade_groups(menu: tuple[Plan, ...]) -> dict[str, list[Plan]]:
	"""Trade plans by type, for the types with two or more plans."""
	groups: dict[str, list[Plan]] = {}
	for plan in menu:
		if plan.kind == "trade":
			groups.setdefault(plan.plan_id.split(":")[0], []).append(plan)
	return {group: members for group, members in groups.items() if len(members) > 1}


def _question(name: str, plan: Plan) -> str:
	"""The follow-up question that covers ``plan``: the price has one per item, because
	each item has its own prices left."""
	return f"{name}_{plan.plan_id.split(':')[1]}" if name == SELL_PRICE else name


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
	"""One plan per legal market, give and destroy option; each is a single action.
	``labels`` names each part of the id after its type, for the follow-up questions."""
	items = {i.slot: describe_item(i) for i in snapshot.inventory}
	listings = {row.index: describe_listing(row) for row in snapshot.market}
	people = {e.index: describe_entity(e) for e in snapshot.entities}
	out = []
	for option in snapshot.options:
		if option.head not in ("Sell", "Buy", "Give", "GiveGold", "Destroy"):
			continue
		parts = [int(part) for part in option.option_id.split(":")[1:]]
		if option.head == "Sell":
			labels = (items.get(parts[0], f"item in slot {parts[0]}"), f"{parts[1]} gold")
			desc = f"List the {labels[0]} for sale at {labels[1]}"
		elif option.head == "Buy":
			labels = (listings.get(parts[0], f"listing {parts[0]}"),)
			desc = f"Buy the {labels[0]}"
		elif option.head == "Give":
			labels = (
				items.get(parts[0], f"item in slot {parts[0]}"),
				people.get(parts[1], f"entity {parts[1]}"),
			)
			desc = f"Give the {labels[0]} to the {labels[1]}"
		elif option.head == "GiveGold":
			labels = (people.get(parts[0], f"entity {parts[0]}"), f"{parts[1]} gold")
			desc = f"Give {labels[1]} to the {labels[0]}"
		else:
			labels = (items.get(parts[0], f"item in slot {parts[0]}"),)
			desc = f"Destroy the {labels[0]}"
		out.append(Plan(option.option_id, "trade", desc, 0, labels=labels))
	return out
