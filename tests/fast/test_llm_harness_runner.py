from llm_harness_fixtures import make_snapshot, make_tiles

from llm_harness.constants import STONE, WATER
from llm_harness.perception import DIRECTIONS, Entity, Item, Option
from llm_harness.runner import next_step

MOVES = tuple(Option(f"move:{d}", "Move", {"Direction": i}) for i, d in enumerate(DIRECTIONS))
STAY = {"Move": {"Direction": 4}}


def npc(index: int, dr: int, dc: int, entity_id: int = 42) -> Entity:
	return Entity(index, entity_id, "npc", dr, dc, 40, 100, 100, 1, 3, 4, 6, 19)


def attacks(index: int) -> tuple[Option, ...]:
	return tuple(
		Option(f"attack:{index}:{s}", "Attack", {"Style": i, "Target": index})
		for i, s in enumerate(("melee", "range", "mage"))
	)


def quiet(**overrides):
	values = {"entities": (), "inventory": (), "options": MOVES, "tiles": make_tiles()}
	values.update(overrides)
	return make_snapshot(**values)


def test_walks_around_a_wall_to_water_and_finishes_beside_it():
	wall = {(r, -1): STONE for r in range(0, 3)}
	tiles = make_tiles({(0, -3): WATER, **wall})
	step = next_step(quiet(tiles=tiles), "drink")
	assert step.option_id == "move:north" and not step.finished  # around the wall's top
	beside = next_step(quiet(tiles=make_tiles({(0, -1): WATER})), "drink")
	assert beside.action == STAY and beside.finished


def test_a_blocked_first_step_waits_instead_of_ending_the_plan():
	tiles = make_tiles({(0, -3): WATER})
	step = next_step(quiet(tiles=tiles, options=(MOVES[0], MOVES[4])), "drink")  # west taken
	assert step.action == STAY and not step.finished


def test_attacks_the_planned_creature_by_its_current_row_with_the_held_weapon():
	creature = npc(index=7, dr=-2, dc=0)
	wand = Item(0, 7, 1, 1, True)
	snapshot = quiet(entities=(creature,), inventory=(wand,), options=MOVES + attacks(7))
	assert next_step(snapshot, "attack:42").option_id == "attack:7:mage"
	bare = quiet(entities=(creature,), options=MOVES + attacks(7))
	assert next_step(bare, "attack:42").option_id == "attack:7:melee"


def test_walks_towards_a_creature_out_of_reach_and_stops_when_it_is_gone():
	far = quiet(entities=(npc(index=3, dr=0, dc=6),))
	assert next_step(far, "attack:42").option_id == "move:east"
	assert next_step(quiet(), "attack:42") is None


def test_flee_steps_away_until_nothing_is_close():
	close = quiet(entities=(npc(index=3, dr=0, dc=-1),))
	assert next_step(close, "flee").option_id == "move:east"
	assert next_step(quiet(entities=(npc(index=3, dr=0, dc=-6),)), "flee") is None


def test_using_an_item_takes_one_tick():
	snapshot = quiet(
		inventory=(Item(2, 16, 1, 3, False),),
		options=(*MOVES, Option("use:2", "Use", {"InventoryItem": 2})),
	)
	step = next_step(snapshot, "use:2")
	assert step.action == {"Use": {"InventoryItem": 2}} and step.finished


def test_a_trade_takes_one_tick():
	snapshot = quiet(
		inventory=(Item(0, 5, 1, 1, False),),
		options=(*MOVES, Option("destroy:0", "Destroy", {"InventoryItem": 0})),
	)
	step = next_step(snapshot, "destroy:0")
	assert step.action == {"Destroy": {"InventoryItem": 0}} and step.finished
