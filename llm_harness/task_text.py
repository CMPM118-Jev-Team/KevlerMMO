"""Plain sentences for nmmo tasks, so Jev reads its goal instead of a code name.

``describe_task(kind, kwargs)`` covers the 22 predicates used by the training
curriculum and the held-out NeurIPS 2023 tasks. ``kind`` is the predicate's name
and ``kwargs`` its arguments as nmmo keeps them: items, skills and tiles are
classes, the rest plain values. Pure: no nmmo import.

Each sentence follows what the predicate counts in ``nmmo.task.base_predicates``
(or ``curriculum_generation.manual_curriculum`` for the two practice tasks):
"of level 3 or higher" because the checks use ``level >=``, "in total" where
events are summed over the episode, "at once" where only the current state counts.
"""

from collections.abc import Callable, Mapping
from typing import Any

# CountEvent events, as "<sentence> <N> times"; EARN_GOLD is logged for the seller
# when a listing is bought
EVENTS = {
	"BUY_ITEM": "Buy an item from the market",
	"CONSUME_ITEM": "Eat or drink an item from your inventory",
	"DESTROY_ITEM": "Destroy an item",
	"DRINK_WATER": "Drink water",
	"EARN_GOLD": "Sell an item on the market",
	"EAT_FOOD": "Eat food",
	"EQUIP_ITEM": "Equip an item",
	"GIVE_GOLD": "Give gold to another agent",
	"GIVE_ITEM": "Give an item to another agent",
	"GO_FARTHEST": "Go farther from where you started than ever before",
	"HARVEST_ITEM": "Harvest an item from a resource",
	"LEVEL_UP": "Gain a skill level",
	"LIST_ITEM": "List an item for sale on the market",
	"PLAYER_KILL": "Defeat an agent or NPC",
	"SCORE_HIT": "Land a hit in combat",
}

# the weapon and ammunition FullyArmed checks, and the tool PracticeSkillWithTool asks for
ARMS = {"melee": ("spear", "whetstone"), "range": ("bow", "arrows"), "mage": ("wand", "runes")}
TOOLS = {
	"melee": "spear",
	"range": "bow",
	"mage": "wand",
	"fishing": "rod",
	"herbalism": "gloves",
	"carving": "axe",
	"prospecting": "pickaxe",
	"alchemy": "chisel",
}


def name(value: Any) -> str:
	"""Lower-case name of an nmmo class argument (``Pickaxe`` -> ``pickaxe``), or the value."""
	text = getattr(value, "__name__", str(value)).lower()
	return "foliage" if text == "foilage" else text  # nmmo spells the tile "Foilage"


def describe_task(kind: str, kwargs: Mapping[str, Any]) -> str:
	"""One sentence for a task; an unknown kind falls back to its name and arguments."""
	describe = KINDS.get(kind)
	if describe is None:
		args = ", ".join(f"{key} {name(value)}" for key, value in kwargs.items())
		return f"Complete the task {kind}" + (f" ({args})." if args else ".")
	return describe(kwargs)


def _times(n: int) -> str:
	return "once" if n == 1 else f"{n} times"


def _plural(item: str, n: int) -> str:
	return item if n == 1 or item.endswith("s") else f"{item}s"


def _a(item: str) -> str:
	if item.endswith("s"):  # gloves, runes, arrows
		return item
	return f"{'an' if item[0] in 'aeiou' else 'a'} {item}"


def _items(verb: str, tail: str = "") -> Callable[[Mapping[str, Any]], str]:
	"""Sentences for the (item, level, quantity) predicates."""

	def describe(kw: Mapping[str, Any]) -> str:
		n, item = int(kw["quantity"]), name(kw["item"])
		return f"{verb} {n} {_plural(item, n)} of level {kw['level']} or higher{tail}."

	return describe


def _consume(kw: Mapping[str, Any]) -> str:
	verb = {"ration": "Eat", "potion": "Drink"}.get(name(kw["item"]), "Consume")
	return _items(verb, " in total")(kw)


def _seen(kw: Mapping[str, Any]) -> str:
	target = kw["target"]
	return target.replace("_", " ") if isinstance(target, str) else f"agent {target}"


KINDS: dict[str, Callable[[Mapping[str, Any]], str]] = {
	"AttainSkill": lambda kw: f"Reach level {kw['level']} in the {name(kw['skill'])} skill.",
	"BuyItem": _items("Buy", " from the market in total"),
	"CanSeeAgent": lambda kw: f"Get close enough to see the {_seen(kw)}.",
	"CanSeeGroup": lambda kw: f"Get close enough to see a member of the {_seen(kw)}.",
	"CanSeeTile": lambda kw: f"Get close enough to see a {name(kw['tile_type'])} tile.",
	"ConsumeItem": _consume,
	"CountEvent": lambda kw: f"{EVENTS.get(kw['event'], kw['event'])} {_times(int(kw['N']))}.",
	"DefeatEntity": lambda kw: (
		f"Defeat {kw['num_agent']} {'NPCs' if kw['agent_type'] == 'npc' else 'other agents'} "
		f"of level {kw['level']} or higher."
	),
	"EarnGold": lambda kw: (
		f"Earn {kw['amount']} gold in total, by selling on the market or looting defeated enemies."
	),
	"EquipItem": lambda kw: f"Equip {_a(name(kw['item']))} of level {kw['level']} or higher.",
	"FullyArmed": lambda kw: (
		"Have a hat, a top, a bottom, "
		f"{_a(ARMS[name(kw['combat_style'])][0])} and {_a(ARMS[name(kw['combat_style'])][1])} "
		f"of level {kw['level']} or higher equipped at once."
	),
	"HarvestItem": _items("Harvest", " in total"),
	"HoardGold": lambda kw: f"Hold {kw['amount']} gold at once.",
	"ListItem": _items("List", " for sale on the market in total"),
	"MakeProfit": lambda kw: (
		f"Make {kw['amount']} gold of profit: gold earned from sales and loot, "
		"minus gold spent on the market."
	),
	"OccupyTile": lambda kw: f"Stand on the map tile at row {kw['row']}, column {kw['col']}.",
	"OwnItem": _items("Have", " in your inventory at once"),
	"PracticeInventoryManagement": lambda kw: (
		f"Stay alive until tick {kw['num_tick']} with at least {kw['space']} inventory slots free."
	),
	"PracticeSkillWithTool": lambda kw: (
		f"Equip {_a(TOOLS[name(kw['skill'])])} and gain {kw['exp']} experience "
		f"in the {name(kw['skill'])} skill."
	),
	"ScoreHit": lambda kw: (
		f"Land {kw['N']} {_plural('hit', int(kw['N']))} with {name(kw['combat_style'])} attacks."
	),
	"SpendGold": lambda kw: f"Spend {kw['amount']} gold in total buying from the market.",
	# nmmo's default task is TickGE without num_tick, which means the end of the game
	"TickGE": lambda kw: (
		f"Stay alive until tick {kw['num_tick']}."
		if "num_tick" in kw
		else "Stay alive until the end of the game."
	),
}
