from llm_harness_fixtures import MOVES, make_tiles, npc, quiet

from llm_harness.constants import FISH, FOLIAGE, ORE, STONE, WATER
from llm_harness.perception import Entity, Item, Listing, Option, describe_entity
from llm_harness.plans import plan_questions, plans, resolve_plan


def by_id(snapshot) -> dict:
	return {p.plan_id: p for p in plans(snapshot)}


def test_drink_walks_next_to_the_nearest_water():
	got = by_id(quiet(tiles=make_tiles({(0, -4): WATER, (5, 5): WATER})))
	assert got["drink"].steps == 3
	assert got["drink"].desc == "Drink at water, refilling water to 100: 3 steps, offset (+0,-3)"


def test_water_behind_stone_is_not_offered():
	wall = {(r, c): STONE for r in range(-7, 8) for c in (-2,)}
	got = by_id(quiet(tiles=make_tiles({(0, -4): WATER, **wall})))
	assert "drink" not in got


def test_gathering_stands_on_the_tile_or_beside_a_fishing_spot():
	tiles = make_tiles({(0, 0): FOLIAGE, (2, 0): ORE, (-3, 0): FISH})
	got = by_id(quiet(tiles=tiles))
	assert got["forage"].steps == 0
	assert got["ore"].steps == 2
	assert got["fish"].steps == 2  # stands at (-2, 0), next to the spot
	assert "tree" not in got and "herb" not in got


def test_close_creature_offers_attack_and_flee():
	got = by_id(quiet(entities=(npc(9, -2, 0),)))
	assert got["attack:9"].steps == 0  # already within reach
	seen = (
		"hostile npc level 4 at distance 2, offset (-2,+0), health 40, item level 1, "
		"you deal 6, it deals 19"
	)
	assert got["attack:9"].desc == f"Attack the {seen}: 0 steps"
	assert (
		got["flee"].desc == f"Flee from the {seen}: step away until no creature is within 3 tiles"
	)


def test_npc_without_adapter_info_is_just_an_npc():
	got = by_id(quiet(entities=(npc(9, -2, 0, npc_type=0),)))
	assert got["attack:9"].desc.startswith("Attack the npc at distance 2")


def test_cornered_agent_is_not_offered_flee():
	toward = (MOVES[3], MOVES[4])  # only west (toward it) and stay are legal
	got = by_id(quiet(entities=(npc(9, 0, -2),), options=toward))
	assert "flee" not in got
	assert "attack:9" in got


def test_far_creature_needs_a_walk_and_no_flee():
	got = by_id(quiet(entities=(npc(4, 0, 7),)))
	assert got["attack:4"].steps == 4
	assert "flee" not in got


def test_walled_in_creature_cannot_be_attacked():
	ring = {(r, c): STONE for r in range(-7, 8) for c in range(-7, 8) if max(abs(r), abs(c)) == 1}
	got = by_id(quiet(entities=(npc(5, 6, 6),), tiles=make_tiles(ring)))
	assert "attack:5" not in got and "flee" not in got


def test_items_follow_the_legal_use_options():
	potions = (Item(2, 17, 2, 1, False), Item(3, 17, 2, 1, False))
	inventory = (Item(0, 16, 1, 2, False), Item(1, 5, 1, 1, True), *potions)
	options = tuple(Option(f"use:{s}", "Use", {"InventoryItem": s}) for s in (0, 1, 3))
	got = by_id(quiet(inventory=inventory, options=options))
	assert got["use:0"].desc == "Eat the ration level 1: +55 food and +55 water"
	assert got["use:3"].desc == "Drink the potion level 2: +60 health"
	assert "use:1" not in got  # equipped spear: Use would take it off
	assert "use:2" not in got  # the potion has no legal Use this tick


def test_market_give_and_destroy_options_become_one_tick_plans():
	options = (
		Option("sell:0:10", "Sell", {"InventoryItem": 0, "Price": 9}),
		Option("buy:4", "Buy", {"MarketItem": 4}),
		Option("give:0:3", "Give", {"InventoryItem": 0, "Target": 3}),
		Option("give_gold:3:1", "GiveGold", {"Price": 0, "Target": 3}),
		Option("destroy:0", "Destroy", {"InventoryItem": 0}),
	)
	friend = Entity(3, 7, "player", 0, 2, 90, 50, 50, 2)
	got = by_id(
		quiet(
			inventory=(Item(0, 5, 1, 1, False),),
			market=(Listing(4, 16, 2, 6),),
			entities=(friend,),
			options=options,
		)
	)
	spear, player = "spear level 1, quantity 1", describe_entity(friend)
	assert got["sell:0:10"].desc == f"List the {spear} for sale at 10 gold"
	assert got["buy:4"].desc == "Buy the ration level 2 for 6 gold"
	assert got["give:0:3"].desc == f"Give the {spear} to the {player}"
	assert got["give_gold:3:1"].desc == f"Give 1 gold to the {player}"
	assert got["destroy:0"].desc == f"Destroy the {spear}"
	assert {p.kind for p in got.values()} == {"trade"}


def test_trades_of_one_type_are_one_entry_with_follow_up_questions():
	sells = tuple(Option(f"sell:{s}:10", "Sell", {"InventoryItem": s, "Price": 9}) for s in (0, 1))
	options = (*sells, Option("buy:4", "Buy", {"MarketItem": 4}))
	inventory = (Item(0, 16, 1, 1, False), Item(1, 5, 1, 1, False))
	menu = plans(quiet(inventory=inventory, market=(Listing(4, 16, 2, 6),), options=options))
	questions = plan_questions(menu)
	assert set(questions) == {"plan", "sell_item"}  # one price, so no price question
	criteria = questions["plan"]["criteria"]
	assert criteria["sell"] == (
		"List an item for sale (it sells only if someone buys it within 3 ticks); "
		"the details are asked separately"
	)
	assert criteria["buy:4"] == "Buy the ration level 2 for 6 gold"  # the only buy stays whole
	assert questions["sell_item"]["criteria"] == {
		"0": "ration level 1, quantity 1",
		"1": "spear level 1, quantity 1",
	}
	assert resolve_plan({"plan": "sell", "sell_item": "1"}, menu) == "sell:1:10"
	assert resolve_plan({"plan": "buy:4"}, menu) == "buy:4"
	assert resolve_plan({"plan": "stay"}, menu) == "stay"
	assert resolve_plan({"plan": "sell", "sell_item": "7"}, menu) is None
	assert resolve_plan({"plan": "fly"}, menu) is None


def test_sell_price_follow_up_explains_the_one_gold_floor():
	options = tuple(
		Option(f"sell:0:{gold}", "Sell", {"InventoryItem": 0, "Price": gold - 1}) for gold in (1, 2)
	)
	menu = plans(quiet(inventory=(Item(0, 16, 1, 1, False),), options=options))
	questions = plan_questions(menu)

	assert set(questions) == {"plan", "sell_price"}
	text = questions["sell_price"]["instructions"]
	assert "unsold at a price above 1 gold" in text
	assert "unsold at 1 gold" in text


def test_asymmetric_trade_options_stay_individual_plans():
	options = tuple(
		Option(f"sell:{slot}:{gold}", "Sell", {"InventoryItem": slot, "Price": gold - 1})
		for slot, gold in ((0, 1), (0, 2), (1, 2))
	)
	inventory = (Item(0, 16, 1, 1, False), Item(1, 16, 1, 1, False))
	menu = plans(quiet(inventory=inventory, options=options))
	questions = plan_questions(menu)

	assert set(questions) == {"plan"}
	assert "sell" not in questions["plan"]["criteria"]
	assert {"sell:0:1", "sell:0:2", "sell:1:2"} <= set(questions["plan"]["criteria"])
	assert resolve_plan({"plan": "sell:1:2"}, menu) == "sell:1:2"
	assert resolve_plan({"plan": "sell"}, menu) is None


def test_every_cartesian_sell_answer_pair_resolves():
	options = tuple(
		Option(f"sell:{slot}:{gold}", "Sell", {"InventoryItem": slot, "Price": gold - 1})
		for slot in (0, 1)
		for gold in (1, 2)
	)
	inventory = (Item(0, 16, 1, 1, False), Item(1, 5, 1, 1, False))
	menu = plans(quiet(inventory=inventory, options=options))

	assert set(plan_questions(menu)) == {"plan", "sell_item", "sell_price"}
	for slot in ("0", "1"):
		for gold in ("1", "2"):
			answers = {"plan": "sell", "sell_item": slot, "sell_price": gold}
			assert resolve_plan(answers, menu) == f"sell:{slot}:{gold}"


def test_the_plan_question_offers_every_plan_and_waiting():
	questions = plan_questions(plans(quiet(tiles=make_tiles({(0, -2): WATER}))))
	assert set(questions) == {"plan"}  # no trades, no follow-ups
	question = questions["plan"]
	assert question["type"] == "choice"
	assert "drop by 5 every tick" in question["instructions"]
	assert "`task.complete` is true the task gives no more reward" in question["instructions"]
	assert question["criteria"] == {
		"drink": "Drink at water, refilling water to 100: 1 step, offset (+0,-1)",
		"stay": "Wait here until something changes",
	}
