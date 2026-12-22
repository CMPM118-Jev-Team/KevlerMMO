"""Shared Snapshot builders for the llm_harness tests.

Not a test module: pytest imports it as a plain helper beside the tests.
"""

from llm_harness.perception import (
	DIRECTIONS,
	MAP_RADIUS,
	MAP_WIDTH,
	Entity,
	Item,
	Listing,
	Option,
	Snapshot,
)

MOVES = tuple(Option(f"move:{d}", "Move", {"Direction": i}) for i, d in enumerate(DIRECTIONS))


def make_small_game(map_dir, agents: int = 2):
	"""A real nmmo game on one map generated into ``map_dir`` (about 2 s). Returns the env
	and its first observations. Imports nmmo here so this module stays nmmo-free."""
	from llm_harness.env import make_env

	# map_size is HarnessConfig's name for nmmo's MAP_N, the number of maps
	env = make_env(agents, 10, path_maps=f"{map_dir}/", map_size=1, generate_maps=True)
	obs, _ = env.reset(seed=1)
	return env, obs


def make_tiles(features: dict | None = None) -> tuple[int, ...]:
	"""An all-grass view; ``features`` maps (dr, dc) offsets from the agent to a material."""
	tiles = [2] * (MAP_WIDTH * MAP_WIDTH)
	for (dr, dc), material in (features or {}).items():
		tiles[(dr + MAP_RADIUS) * MAP_WIDTH + dc + MAP_RADIUS] = material
	return tuple(tiles)


def make_snapshot(**overrides) -> Snapshot:
	values = {
		"agent_id": 1,
		"tick": 10,
		"horizon": 1024,
		"health": 100,
		"food": 80,
		"water": 90,
		"gold": 5,
		"task_text": "Eat 3 food.",
		"task_progress": 0.5,
		"task_completed": False,
		"reward": 0.25,
		"tiles": tuple([2] * (MAP_WIDTH * MAP_WIDTH)),
		"entities": (
			Entity(3, 7, "player", 0, 1, 90, 50, 50, 2),
			Entity(5, 9, "npc", -2, 0, 40, 100, 100, 1),
		),
		"inventory": (Item(0, 16, 1, 2, False),),
		"market": (Listing(4, 5, 3, 4),),
		"options": (
			Option("move:north", "Move", {"Direction": 0}),
			Option("move:stay", "Move", {"Direction": 4}),
			Option("attack:3:melee", "Attack", {"Style": 0, "Target": 3}),
		),
		"history": ("tick 9: move:north -> +0.00",),
	}
	values.update(overrides)
	return Snapshot(**values)


def quiet(**overrides) -> Snapshot:
	"""Open grass, every move legal, no creatures or items unless the test adds them."""
	values = {"entities": (), "inventory": (), "options": MOVES, "tiles": make_tiles()}
	values.update(overrides)
	return make_snapshot(**values)


def npc(entity_id: int = 42, dr: int = 0, dc: int = 0, npc_type: int = 3, index: int | None = None):
	"""A level-4 NPC, hostile by default: we deal 6 per hit, it deals 19. Row = id unless given."""
	row = entity_id if index is None else index
	return Entity(row, entity_id, "npc", dr, dc, 40, 100, 100, 1, npc_type, 4, 6, 19)


def full_menu() -> tuple[Option, ...]:
	"""One legal option per head, with two choices wherever a head needs two."""
	return (
		Option("move:north", "Move", {"Direction": 0}),
		Option("move:east", "Move", {"Direction": 2}),
		Option("move:stay", "Move", {"Direction": 4}),
		Option("attack:3:melee", "Attack", {"Style": 0, "Target": 3}),
		Option("attack:3:range", "Attack", {"Style": 1, "Target": 3}),
		Option("attack:5:melee", "Attack", {"Style": 0, "Target": 5}),
		Option("attack:5:range", "Attack", {"Style": 1, "Target": 5}),
		Option("use:0", "Use", {"InventoryItem": 0}),
		Option("destroy:0", "Destroy", {"InventoryItem": 0}),
		Option("sell:0:10", "Sell", {"InventoryItem": 0, "Price": 9}),
		Option("sell:0:50", "Sell", {"InventoryItem": 0, "Price": 49}),
		Option("buy:4", "Buy", {"MarketItem": 4}),
		Option("buy:6", "Buy", {"MarketItem": 6}),
		Option("give:0:3", "Give", {"InventoryItem": 0, "Target": 3}),
		Option("give:0:5", "Give", {"InventoryItem": 0, "Target": 5}),
		Option("give_gold:3:1", "GiveGold", {"Price": 0, "Target": 3}),
		Option("give_gold:5:1", "GiveGold", {"Price": 0, "Target": 5}),
	)


def full_snapshot(**overrides) -> Snapshot:
	values = {
		"options": full_menu(),
		"market": (Listing(4, 5, 3, 4), Listing(6, 6, 1, 2)),
	}
	values.update(overrides)
	return make_snapshot(**values)
