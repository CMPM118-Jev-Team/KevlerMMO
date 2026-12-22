"""Fixed task panel and scoring for the representative PvE evaluation (pure)."""

import random

CATEGORIES = ("survival", "combat", "exploration", "skill", "item", "market")
CATEGORY_WEIGHT = 100 / 6
PANEL_AGENTS = {"survival": 2, "combat": 3, "exploration": 2, "skill": 4, "item": 16, "market": 5}

_TASK_KEYS = {
	"survival": ("TickGE",),
	"combat": ("PLAYER_KILL", "DefeatEntity"),
	"exploration": ("GO_FARTHEST", "OccupyTile"),
	"skill": ("AttainSkill",),
	"item": ("HarvestItem", "ConsumeItem", "EquipItem", "FullyArmed"),
	"market": ("EARN_GOLD", "BUY_ITEM", "EarnGold", "HoardGold", "MakeProfit"),
}


def category_for(task_name: str) -> str:
	"""Official category of a curriculum task, from its name."""
	for category, keys in _TASK_KEYS.items():
		if any(key in task_name for key in keys):
			return category
	raise ValueError(f"task has no benchmark category: {task_name}")


def select_panel(
	task_names: list[str], seed: int = 1, *, counts: dict[str, int] = PANEL_AGENTS
) -> list[tuple[str, int]]:
	"""Pick ``(category, task_index)`` for each agent, deterministically."""
	unknown = set(counts) - set(CATEGORIES)
	if unknown:
		raise ValueError(f"unknown benchmark categories: {sorted(unknown)}")
	rng = random.Random(seed)
	by_category = {category: [] for category in CATEGORIES}
	for index, name in enumerate(task_names):
		by_category[category_for(name)].append(index)
	panel = []
	for category in CATEGORIES:
		pool = by_category[category]
		count = counts.get(category, 0)
		if count and not pool:
			raise ValueError(f"no tasks for benchmark category: {category}")
		rng.shuffle(pool)
		if pool:
			panel.extend((category, pool[i % len(pool)]) for i in range(count))
	return panel


def summarize(rows: list[dict]) -> dict:
	"""Official category-weighted score over the panel's agent results."""
	by_category = {category: [] for category in CATEGORIES}
	for row in rows:
		category = row["category"]
		if category not in by_category:
			raise ValueError(f"unknown benchmark category: {category!r}")
		by_category[category].append(row)
	categories = {}
	for category, items in by_category.items():
		progress = sum(float(row["progress"]) for row in items) / len(items) if items else 0.0
		done = sum(bool(row.get("completed")) for row in items) / len(items) if items else 0.0
		categories[category] = {
			"progress": progress,
			"weighted_score": progress * CATEGORY_WEIGHT,
			"agents": len(items),
			"completed": done,
		}
	return {
		"weighted_score": sum(item["weighted_score"] for item in categories.values()),
		"mean_progress": (sum(float(row["progress"]) for row in rows) / len(rows) if rows else 0.0),
		"completed": (sum(bool(row.get("completed")) for row in rows) / len(rows) if rows else 0.0),
		"categories": categories,
	}
