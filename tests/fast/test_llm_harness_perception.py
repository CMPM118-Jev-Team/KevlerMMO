import json

import pytest
from llm_harness_fixtures import full_menu, full_snapshot, make_snapshot, make_tiles

from llm_harness import constants as C
from llm_harness.perception import (
	GLYPH_NAMES,
	GLYPHS,
	MAP_GLYPH_ORDER,
	MAP_WIDTH,
	MATERIAL_GLYPHS,
	MATERIAL_ORDER,
	Entity,
	Item,
	Listing,
	Option,
	Sale,
	describe_entity,
	describe_item,
	legal_view,
	render_entities,
	render_inventory,
	render_map,
	render_map_state,
	render_market,
	render_prompt,
	to_state,
)


def test_render_map_marks_self_and_unknown_materials():
	tiles = [2] * (MAP_WIDTH * MAP_WIDTH)
	tiles[0] = 99
	lines = render_map(tuple(tiles)).splitlines()

	assert len(lines) == MAP_WIDTH
	assert all(len(line) == MAP_WIDTH for line in lines)
	assert lines[0][0] == "?"
	assert lines[0][1] == "."
	assert lines[MAP_WIDTH // 2][MAP_WIDTH // 2] == "@"


def test_glyphs_are_injective_and_cover_distinct_materials():
	glyphs = list(GLYPHS.values())
	assert len(glyphs) == len(set(glyphs))
	assert GLYPHS[C.VOID] == "_"
	assert GLYPHS[C.OCEAN] == "="
	assert GLYPHS[C.WATER] == "~"
	assert GLYPHS[C.FRAGMENT] == "d"
	assert GLYPHS[C.FISH] == "F"
	assert set(MATERIAL_GLYPHS.values()) == set(GLYPHS.values())
	assert set(MATERIAL_ORDER) == set(GLYPH_NAMES.values()) - {"you", "unknown"}
	assert set(MAP_GLYPH_ORDER) == set(GLYPHS.values()) | {"?"}


def test_render_map_rejects_wrong_length():
	with pytest.raises(ValueError, match="225 material ids"):
		render_map((2, 2, 2))


def test_to_state_reports_the_tile_under_the_self_marker():
	tiles = [C.GRASS] * (MAP_WIDTH * MAP_WIDTH)
	center = MAP_WIDTH // 2
	tiles[center * MAP_WIDTH + center] = C.FOLIAGE
	snapshot = make_snapshot(tiles=tuple(tiles))

	assert render_map(snapshot.tiles).splitlines()[center][center] == "@"
	assert to_state(snapshot)["you"]["tile"] == "f"


def test_render_map_state_has_legend_grid_and_spatial_facts():
	tiles = make_tiles(
		{
			(-1, 0): C.WATER,
			(0, 1): C.FOLIAGE,
			(1, 0): C.STONE,
			(0, -1): C.OCEAN,
			(-1, 1): C.TREE,
			(1, 1): C.FRAGMENT,
			(1, -1): C.FISH,
			(-1, -1): C.CRYSTAL,
			(-7, -7): C.VOID,
			(-7, 7): C.SCRUB,
			(7, -7): C.WEEDS,
			(7, 7): C.HERB,
		}
	)

	lines = render_map_state(tiles).splitlines()

	assert len(lines) == 1 + MAP_WIDTH + 8
	assert lines[0] == (
		"@=you _=void ~=water ==ocean .=grass %=scrub f=foliage #=stone "
		"*=tree d=fragment C=crystal w=weeds h=herb F=fish"
	)
	assert lines[1] == "_.............%"
	assert lines[7] == "......C~*......"
	assert lines[8] == "......=@f......"
	assert lines[9] == "......F#d......"
	assert lines[15] == "w.............h"
	assert lines[16:] == [
		"Directly adjacent to @: north=water, east=foliage, south=stone, west=ocean.",
		"Diagonally adjacent to @: northeast=tree, southeast=fragment, "
		"southwest=fish, northwest=crystal.",
		"Same row as @ (excluding @; zero counts omitted): grass 12, foliage 1, ocean 1.",
		"Nearest from @: void north 7 west 7, water north 1, grass west 2, "
		"scrub north 7 east 7, foliage east 1, stone south 1, tree north 1 east 1, "
		"fragment south 1 east 1, crystal north 1 west 1, weeds south 7 west 7, "
		"herb south 7 east 7, fish south 1 west 1, ocean west 1.",
		"Same column as @ (excluding @; zero counts omitted): water 1, grass 12, stone 1.",
		"On the whole map: void 1, water 1, grass 212, scrub 1, foliage 1, stone 1, "
		"tree 1, fragment 1, crystal 1, weeds 1, herb 1, fish 1, ocean 1.",
		"2 tiles from @: north=grass, east=grass, south=grass, west=grass.",
		"Corners: top-left=void, top-right=scrub, bottom-left=weeds, bottom-right=herb.",
	]


def test_render_map_state_omits_zero_counts():
	tiles = make_tiles()
	lines = render_map_state(tiles).splitlines()

	assert lines[18] == "Same row as @ (excluding @; zero counts omitted): grass 14."
	assert lines[20] == "Same column as @ (excluding @; zero counts omitted): grass 14."
	assert lines[21] == "On the whole map: grass 224."
	assert lines[22] == "2 tiles from @: north=grass, east=grass, south=grass, west=grass."
	assert lines[23] == (
		"Corners: top-left=grass, top-right=grass, bottom-left=grass, bottom-right=grass."
	)


def test_render_map_state_counts_unknown_tiles():
	tiles = make_tiles({(-1, 0): 99})
	lines = render_map_state(tiles).splitlines()

	assert lines[16] == (
		"Directly adjacent to @: north=unknown, east=grass, south=grass, west=grass."
	)
	assert lines[18] == "Same row as @ (excluding @; zero counts omitted): grass 14."
	assert lines[19] == "Nearest from @: grass west 1, unknown north 1."
	assert lines[20] == "Same column as @ (excluding @; zero counts omitted): grass 13, unknown 1."
	assert lines[21] == "On the whole map: grass 223, unknown 1."


def test_render_map_state_handles_an_all_unknown_row_and_column():
	tiles = make_tiles({(0, dc): 99 for dc in range(-7, 8)} | {(dr, 0): 99 for dr in range(-7, 8)})
	lines = render_map_state(tiles).splitlines()

	assert lines[18] == "Same row as @ (excluding @; zero counts omitted): unknown 14."
	assert lines[20] == "Same column as @ (excluding @; zero counts omitted): unknown 14."


def test_render_entities_keeps_action_index_and_signed_offset():
	entity = Entity(
		index=7, entity_id=42, kind="npc", dr=-1, dc=3, health=5, food=6, water=7, item_level=8
	)

	line = render_entities((entity,))

	assert line.startswith("[7] npc d=(-1,+3)")
	assert "hp=5 food=6 water=7 lvl=8" in line


def test_render_entities_handles_empty_view():
	assert render_entities(()) == "none in view"


def test_render_market_filters_by_gold_and_sorts_by_price():
	market = (
		Listing(0, 5, 2, 50),
		Listing(1, 6, 1, 3),
		Listing(2, 7, 1, 10),
	)

	lines = render_market(market, gold=10).splitlines()

	assert lines == ["[1] bow lvl=1 price=3g", "[2] wand lvl=1 price=10g"]


def test_render_market_handles_nothing_affordable():
	assert render_market((Listing(0, 5, 1, 99),), gold=1) == "nothing you can afford"


def test_render_prompt_contains_goal_vitals_and_option_ids():
	prompt = render_prompt(make_snapshot())

	assert "tick 10/1024, agent 1" in prompt
	assert "Goal: Eat 3 food. [progress 50%]" in prompt
	assert "health=100 food=80 water=90 gold=5" in prompt
	assert "Local map (15x15):" in prompt
	assert "Directly adjacent to @:" in prompt
	assert "move:north" in prompt
	assert "attack:3:melee" in prompt


def test_render_prompt_marks_completed_task():
	prompt = render_prompt(make_snapshot(task_completed=True))
	assert "Goal: Eat 3 food. [complete]" in prompt


def test_render_prompt_handles_empty_optional_sections():
	prompt = render_prompt(make_snapshot(entities=(), inventory=(), market=(), history=()))

	assert "none in view" in prompt
	assert "empty" in prompt
	assert "nothing you can afford" in prompt
	assert "Last actions:\nnone" in prompt


def test_describe_entity_adds_type_level_and_damage_for_typed_npcs():
	hostile = Entity(
		5, 9, "npc", -2, 0, 40, 100, 100, 1, npc_type=3, level=4, dmg_out=12, dmg_in=64
	)
	assert describe_entity(hostile) == (
		"hostile npc level 4 at distance 2, offset (-2,+0), health 40, item level 1, "
		"you deal 12, it deals 64"
	)
	player = Entity(3, 7, "player", 0, 1, 90, 50, 50, 2)
	assert (
		describe_entity(player) == "player at distance 1, offset (+0,+1), health 90, item level 2"
	)


def test_snapshot_distance_is_chebyshev():
	entity = Entity(0, 1, "player", 3, -5, 1, 1, 1, 1)
	assert entity.distance == 5


def test_legal_view_groups_every_head():
	view = legal_view(full_menu())

	assert view["move"] == ["north", "east", "stay"]
	assert view["attack_targets"] == [3, 5]
	assert view["attack_styles"] == ["melee", "range"]
	assert view["use"] == [0]
	assert view["destroy"] == [0]
	assert view["sell"] == {"slots": [0], "gold": [10, 50]}
	assert view["buy"] == [4, 6]
	assert view["give"] == {"slots": [0], "targets": [3, 5]}
	assert view["give_gold"] == {"targets": [3, 5], "gold": [1]}


def test_legal_view_factors_sell_prices_instead_of_the_cartesian_product():
	options = tuple(
		Option(f"sell:0:{gold}", "Sell", {"InventoryItem": 0, "Price": gold - 1})
		for gold in range(1, 13)
	)

	assert legal_view(options)["sell"] == {"slots": [0], "gold": list(range(1, 13))}


@pytest.mark.parametrize(
	("head", "options"),
	[
		(
			"attack",
			(
				Option("attack:3:melee", "Attack", {"Style": 0, "Target": 3}),
				Option("attack:5:range", "Attack", {"Style": 1, "Target": 5}),
			),
		),
		(
			"sell",
			(
				Option("sell:0:1", "Sell", {"InventoryItem": 0, "Price": 0}),
				Option("sell:1:2", "Sell", {"InventoryItem": 1, "Price": 1}),
			),
		),
		(
			"give",
			(
				Option("give:0:3", "Give", {"InventoryItem": 0, "Target": 3}),
				Option("give:1:5", "Give", {"InventoryItem": 1, "Target": 5}),
			),
		),
		(
			"give_gold",
			(
				Option("give_gold:3:1", "GiveGold", {"Price": 0, "Target": 3}),
				Option("give_gold:5:2", "GiveGold", {"Price": 1, "Target": 5}),
			),
		),
	],
)
def test_legal_view_rejects_an_asymmetric_product(head, options):
	with pytest.raises(ValueError, match=f"{head} options must cover the full product"):
		legal_view(options)


def test_legal_view_omits_empty_heads():
	assert legal_view((Option("move:stay", "Move", {"Direction": 4}),)) == {"move": ["stay"]}


def test_legal_view_of_an_empty_menu_is_empty():
	assert legal_view(()) == {}


def test_to_state_is_json_serialisable_and_names_its_parts():
	state = to_state(full_snapshot())
	round_tripped = json.loads(json.dumps(state))

	assert round_tripped == state
	assert state["tick"] == 10
	assert state["ticks_left"] == 1014
	assert state["you"] == {
		"agent_id": 1,
		"health": 100,
		"food": 80,
		"water": 90,
		"gold": 5,
		"tile": ".",
	}
	assert state["task"] == {"text": "Eat 3 food.", "progress": 0.5, "complete": False}
	assert state["reward_last_tick"] == 0.25
	assert state["map"] == render_map_state(full_snapshot().tiles)
	map_lines = state["map"].splitlines()
	assert len(map_lines) == 1 + MAP_WIDTH + 8
	assert map_lines[0].startswith("@=you ")
	assert map_lines[1 + MAP_WIDTH // 2][MAP_WIDTH // 2] == "@"
	assert state["entities"][0] == {
		"target": 3,
		"kind": "player",
		"distance": 1,
		"dr": 0,
		"dc": 1,
		"health": 90,
		"food": 50,
		"water": 50,
		"item_level": 2,
	}
	assert state["inventory"] == [
		{"slot": 0, "item": "ration", "level": 1, "quantity": 2, "equipped": False}
	]
	assert state["market"][0] == {"buy_index": 4, "item": "spear", "level": 3, "price": 4}
	assert state["legal"] == legal_view(full_snapshot().options)
	assert state["history"] == ["tick 9: move:north -> +0.00"]


def test_a_listed_item_shows_its_price_and_others_do_not():
	listed, plain = Item(0, 16, 1, 2, False, listed_price=10), Item(1, 5, 1, 1, False)
	first, second = to_state(make_snapshot(inventory=(listed, plain)))["inventory"]
	assert first["listed_for"] == 10
	assert "listed_for" not in second
	assert describe_item(listed) == "ration level 1, quantity 2, listed for 10 gold"
	assert render_inventory((listed,)) == "[0] ration lvl=1 qty=2 (listed for 10g)"


def test_to_state_reports_how_earlier_listings_went():
	assert to_state(make_snapshot())["your_sales"] == []
	assert to_state(make_snapshot(sales=(Sale(16, 1, 2, 3, 1),)))["your_sales"] == [
		{"item": "ration", "level": 1, "price": 2, "sold": 3, "unsold": 1}
	]


def test_to_state_keeps_history_short():
	state = to_state(make_snapshot(history=tuple(f"tick {tick}" for tick in range(20))))

	assert len(state["history"]) == 8
	assert state["history"][-1] == "tick 19"


def test_to_state_respects_the_entity_limit():
	entities = tuple(
		Entity(index, index, "player", 0, index, 100, 100, 100, 1) for index in range(30)
	)
	state = to_state(make_snapshot(entities=entities), entity_limit=5)

	assert len(state["entities"]) == 5


def test_to_state_handles_a_finished_episode():
	state = to_state(make_snapshot(tick=2000, horizon=1024))
	assert state["ticks_left"] == 0
