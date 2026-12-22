"""The adapter's NPC fields (type, level, damage) in a small real game.

One game for the module: a hostile NPC beside player 1 (bare hands) and a passive one
beside player 2 (holding a wand), then a single step so both appear in the observations.
"""

import pytest

pytest.importorskip("nmmo")

import numpy as np
from llm_harness_fixtures import make_small_game
from nmmo.entity.npc import NPC
from nmmo.lib.event_log import EventState
from nmmo.systems import item as nmmo_item
from nmmo.task import base_predicates as bp
from nmmo.task.task_api import Task
from nmmo.task.task_spec import TaskSpec

from llm_harness import constants as C
from llm_harness.actions import DEFAULT_SELL_PRICES
from llm_harness.adapter import ITEM_COLS, _market, snapshot, task_kind
from llm_harness.combat import preview_damage
from llm_harness.env import make_tasks
from llm_harness.perception import STYLES, Sale


def spawn_beside(env, agent_id: int, danger: float):
	"""Spawn an NPC next to the agent the way nmmo does (level, style, equipment)."""
	realm = env.realm
	row, col = realm.players[agent_id].pos
	for dr, dc in ((0, 2), (2, 0), (0, -2), (-2, 0)):
		npc = NPC.default_spawn(
			realm, (row + dr, col + dc), realm.npcs.next_id, np.random.default_rng(0), danger
		)
		if npc:
			realm.npcs.spawn_entity(npc)
			realm.npcs.next_id -= 1
			return npc
	raise AssertionError("no free tile beside the agent")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
	env, _ = make_small_game(tmp_path_factory.mktemp("maps"))
	wand = nmmo_item.Wand(env.realm, 1)
	env.realm.players[2].inventory.receive(wand)
	wand.use(env.realm.players[2])
	hostile = spawn_beside(env, 1, danger=0.9)
	passive = spawn_beside(env, 2, danger=0.1)
	obs, *_ = env.step({})
	return env, obs, hostile, passive


def row_for(world, agent_id: int, npc):
	env, obs, *_ = world
	return next(e for e in snapshot(env, agent_id, obs).entities if e.entity_id == npc.ent_id)


def test_hostile_npc_gets_type_level_and_both_damages(world):
	env, _, hostile, _ = world
	me = env.realm.players[1]
	row = row_for(world, 1, hostile)
	assert row.npc_type == hostile.npc_type.val == 3
	assert row.level == max(getattr(hostile.skills, s).level.val for s in STYLES) > 1
	assert row.dmg_out == preview_damage(env.config, me, hostile, "melee")  # bare hands
	assert snapshot(env, 1, world[1]).held_style == "melee"
	style = hostile.skills.style.__name__.lower()
	assert row.dmg_in == preview_damage(env.config, hostile, me, style) > 0


def test_passive_npc_never_hits_back_and_a_wand_attacks_with_magic(world):
	env, _, _, passive = world
	row = row_for(world, 2, passive)
	assert row.npc_type == 1
	assert row.dmg_in == 0
	assert row.dmg_out == preview_damage(env.config, env.realm.players[2], passive, "mage")
	assert snapshot(env, 2, world[1]).held_style == "mage"


def test_nmmo_s_default_task_reads_as_staying_alive(world):
	env, obs, *_ = world
	assert snapshot(env, 1, obs).task_text == "Stay alive until the end of the game."


def test_players_keep_the_defaults(world):
	env, obs, *_ = world
	you = next(e for e in snapshot(env, 1, obs).entities if e.kind == "you")
	assert (you.npc_type, you.level, you.dmg_out, you.dmg_in) == (0, 0, 0, 0)


def test_the_task_sentence_and_progress_come_from_the_agent_s_own_task(tmp_path):
	env, _ = make_small_game(tmp_path)
	two_ticks = TaskSpec(eval_fn=bp.TickGE, eval_fn_kwargs={"num_tick": 2})
	obs, _ = env.reset(seed=1, make_task_fn=lambda: make_tasks(env, two_ticks))
	first = snapshot(env, 1, obs)
	assert (first.task_text, first.task_progress, first.task_completed) == (
		"Stay alive until tick 2.",
		0.0,
		False,
	)
	obs, *_ = env.step({})
	assert snapshot(env, 1, obs).task_progress == 0.5
	obs, *_ = env.step({})
	done = snapshot(env, 1, obs)
	assert (done.task_progress, done.task_completed) == (1.0, True)
	given = snapshot(env, 1, obs, task_text="Eat.", task_progress=0.25, task_completed=False)
	assert (given.task_text, given.task_progress, given.task_completed) == ("Eat.", 0.25, False)


def test_a_task_made_from_a_plain_function_is_named_after_it():
	def reach_the_coast(_gs):
		return 0.0

	task = Task(reach_the_coast, [1])
	assert task_kind(task) == ("reach_the_coast", {})
	task.name = "my own task"
	assert task_kind(task) == ("my own task", {})


def test_an_agent_sees_its_own_listing_in_its_inventory_and_not_as_a_purchase(tmp_path):
	env, _ = make_small_game(tmp_path)
	seller, buyer = env.realm.players[1], env.realm.players[2]
	seller.inventory.receive(nmmo_item.Ration(env.realm, 1))
	for player in (seller, buyer):
		player.gold.update(9)
	obs, *_ = env.step({})
	slot = next(i.slot for i in snapshot(env, 1, obs).inventory if i.name == "ration")
	obs, *_ = env.step({1: {"Sell": {"InventoryItem": slot, "Price": 4}}})
	mine, theirs = snapshot(env, 1, obs), snapshot(env, 2, obs)
	assert [i.listed_price for i in mine.inventory if i.name == "ration"] == [5]
	assert mine.market == ()
	assert [(row.name, row.price) for row in theirs.market] == [("ration", 5)]
	ticks = 0
	while any(i.listed_price for i in snapshot(env, 1, obs).inventory):
		obs, *_ = env.step({})
		ticks += 1
	assert ticks == C.LISTING_TICKS


def test_copies_of_a_listing_do_not_push_others_off_the_market(tmp_path):
	env, _ = make_small_game(tmp_path)
	env.realm.players[2].gold.update(50)
	seller = env.realm.players[1]

	def put_up(item, price: int):
		seller.inventory.receive(item)
		env.realm.exchange.sell(seller, item, price, env.realm.tick)

	for _ in range(9):
		put_up(nmmo_item.Ration(env.realm, 1), 1)
	put_up(nmmo_item.Ration(env.realm, 1), 2)
	put_up(nmmo_item.Hat(env.realm, 1), 3)
	obs, *_ = env.step({})
	assert len(env.obs[2].market.values) >= 11
	buyable = obs[2]["ActionTargets"]["Buy"]["MarketItem"]
	assert len(_market(env.obs[2], buyable)) == 3
	# a limit below the number of copies: it used to return two of the rations at 1 gold
	assert [(row.name, row.price) for row in _market(env.obs[2], buyable, limit=2)] == [
		("ration", 1),
		("ration", 2),
	]
	view = snapshot(env, 2, obs)
	assert [row.price for row in view.market] == [1, 2, 3]
	assert [o.args["MarketItem"] for o in view.options if o.head == "Buy"] == [
		row.index for row in view.market
	]


def test_a_full_inventory_shows_only_listings_it_can_still_buy(tmp_path):
	env, _ = make_small_game(tmp_path)
	buyer, seller = env.realm.players[2], env.realm.players[1]
	buyer.gold.update(50)
	buyer.inventory.receive(nmmo_item.Arrow(env.realm, 1))
	while len(buyer.inventory.items) < env.config.ITEM_INVENTORY_CAPACITY:
		buyer.inventory.receive(nmmo_item.Ration(env.realm, 1))
	for item, price in ((nmmo_item.Hat(env.realm, 1), 1), (nmmo_item.Arrow(env.realm, 1), 2)):
		seller.inventory.receive(item)
		env.realm.exchange.sell(seller, item, price, env.realm.tick)
	obs, *_ = env.step({})
	view = snapshot(env, 2, obs)
	# a full inventory can only take more of the arrows it already stacks, not the hat
	assert [(row.name, row.price) for row in view.market] == [("arrow", 2)]
	assert [o.args["MarketItem"] for o in view.options if o.head == "Buy"] == [
		row.index for row in view.market
	]


def test_the_largest_of_the_matching_stacks_is_kept(tmp_path):
	env, _ = make_small_game(tmp_path, agents=3)
	env.realm.players[3].gold.update(50)
	for agent_id, quantity in ((1, 1), (2, 20)):
		arrows = nmmo_item.Arrow(env.realm, 1)
		arrows.quantity.update(quantity)
		env.realm.players[agent_id].inventory.receive(arrows)
		env.realm.exchange.sell(env.realm.players[agent_id], arrows, 5, env.realm.tick)
	obs, *_ = env.step({})
	(row,) = snapshot(env, 3, obs).market
	assert row.quantity == 20
	assert env.obs[3].market.values[row.index][ITEM_COLS["quantity"]] == 20  # buys that one


def test_a_listing_says_what_the_item_does_and_whether_the_agent_can_use_it(tmp_path):
	env, _ = make_small_game(tmp_path)
	seller, buyer = env.realm.players[1], env.realm.players[2]
	buyer.gold.update(99)
	buyer.skills.range.level.update(3)
	wares = (
		(nmmo_item.Ration, 1),
		(nmmo_item.Potion, 2),
		(nmmo_item.Hat, 4),
		(nmmo_item.Rod, 1),
		(nmmo_item.Bow, 3),
		(nmmo_item.Spear, 3),
		(nmmo_item.Arrow, 4),
	)
	for price, (kind, level) in enumerate(wares, start=1):
		item = kind(env.realm, level)
		seller.inventory.receive(item)
		env.realm.exchange.sell(seller, item, price, env.realm.tick)
	obs, *_ = env.step({})
	assert [(row.name, row.effect, row.usable) for row in snapshot(env, 2, obs).market] == [
		("ration", "+55 food and water", True),
		("potion", "+60 health", True),  # the best skill, range 3, counts here
		("hat", "+12 defense", False),
		("rod", "+15 defense", True),
		("bow", "+20 range attack", True),
		("spear", "+20 melee attack", False),  # melee is still 1
		("arrow", "+45 range attack", False),
	]
	# the same rule as nmmo's own Use mask, once the buyer owns them
	for kind, level in wares:
		buyer.inventory.receive(kind(env.realm, level))
	obs, *_ = env.step({})
	view = snapshot(env, 2, obs)
	names = {item.slot: item.name for item in view.inventory}
	can_use = {names[o.args["InventoryItem"]] for o in view.options if o.head == "Use"}
	assert can_use == {row.name for row in view.market if row.usable}


def test_the_sales_record_counts_sold_and_unsold_listings(tmp_path):
	env, _ = make_small_game(tmp_path)
	seller, buyer = env.realm.players[1], env.realm.players[2]
	for item in (nmmo_item.Ration(env.realm, 1), nmmo_item.Whetstone(env.realm, 1)):
		seller.inventory.receive(item)
	buyer.inventory.receive(nmmo_item.Whetstone(env.realm, 1))  # a bought stack merges into it
	buyer.gold.update(50)
	obs, *_ = env.step({})

	def sell(name: str, gold: int, *, bought: bool):
		"""List the item, then have agent 2 buy it at once or let the listing run out."""
		nonlocal obs
		slot = next(i.slot for i in snapshot(env, 1, obs).inventory if i.name == name)
		obs, *_ = env.step({1: {"Sell": {"InventoryItem": slot, "Price": gold - 1}}})
		before = snapshot(env, 1, obs).sales
		if bought:
			row = snapshot(env, 2, obs).market[0].index
			obs, *_ = env.step({2: {"Buy": {"MarketItem": row}}})
		for _ in range(0 if bought else C.LISTING_TICKS):
			obs, *_ = env.step({})
		return before

	assert sell("ration", 20, bought=False) == ()  # still up, so not counted yet
	assert snapshot(env, 1, obs).sales == (Sale(16, 1, 20, 0, 1),)
	sell("ration", 5, bought=True)
	sell("whetstone", 2, bought=True)
	assert [(s.price, s.sold, s.unsold) for s in snapshot(env, 1, obs).sales] == [
		(2, 1, 0),
		(5, 1, 0),
		(20, 0, 1),
	]
	assert snapshot(env, 2, obs).sales == ()  # the buyer listed nothing


def test_the_last_failed_price_is_hidden_until_the_item_sells(tmp_path):
	env, _ = make_small_game(tmp_path)
	seller, buyer = env.realm.players[1], env.realm.players[2]
	for item in (nmmo_item.Ration(env.realm, 1), nmmo_item.Ration(env.realm, 2)):
		seller.inventory.receive(item)
	buyer.gold.update(50)
	obs, *_ = env.step({})

	def hidden(level: int = 1) -> set[int]:
		"""The default prices missing from the menu for the ration of this level."""
		view = snapshot(env, 1, obs)
		slot = next(i.slot for i in view.inventory if i.level == level and i.name == "ration")
		offered = {o.args["Price"] for o in view.options if o.option_id.startswith(f"sell:{slot}:")}
		return {price + 1 for price in set(DEFAULT_SELL_PRICES) - offered}

	def sell(gold: int, *, bought: bool = False):
		nonlocal obs
		view = snapshot(env, 1, obs)
		slot = next(i.slot for i in view.inventory if i.level == 1 and i.name == "ration")
		obs, *_ = env.step({1: {"Sell": {"InventoryItem": slot, "Price": gold - 1}}})
		if bought:
			row = snapshot(env, 2, obs).market[0].index
			obs, *_ = env.step({2: {"Buy": {"MarketItem": row}}})
			seller.inventory.receive(nmmo_item.Ration(env.realm, 1))  # another one to sell
			obs, *_ = env.step({})
		else:
			for _ in range(C.LISTING_TICKS):
				obs, *_ = env.step({})

	assert hidden() == set()
	sell(8)
	assert hidden() == {8}
	assert hidden(level=2) == set()  # another level has its own record
	sell(5)
	assert hidden() == {5}  # only the latest
	sell(3, bought=True)
	assert hidden() == set()  # a sale brings the price back


def test_market_history_tracks_new_events_without_requerying_by_event(tmp_path, monkeypatch):
	env, _ = make_small_game(tmp_path)
	seller, buyer = env.realm.players[1], env.realm.players[2]
	seller.inventory.receive(nmmo_item.Ration(env.realm, 1))
	buyer.gold.update(10)
	obs, *_ = env.step({})

	def fail_by_event(*args, **kwargs):
		raise AssertionError("market history should read new Event rows incrementally")

	monkeypatch.setattr(EventState.Query, "by_event", fail_by_event)
	assert snapshot(env, 1, obs).sales == ()
	assert snapshot(env, 2, obs).sales == ()
	slot = next(i.slot for i in snapshot(env, 1, obs).inventory if i.name == "ration")
	obs, *_ = env.step({1: {"Sell": {"InventoryItem": slot, "Price": 1}}})
	row = snapshot(env, 2, obs).market[0].index
	obs, *_ = env.step({2: {"Buy": {"MarketItem": row}}})
	assert snapshot(env, 1, obs).sales == (Sale(16, 1, 2, 1, 0),)


def test_a_listed_stack_that_grows_before_it_is_bought_counts_as_sold(tmp_path):
	env, _ = make_small_game(tmp_path)
	seller, buyer = env.realm.players[1], env.realm.players[2]
	seller.inventory.receive(nmmo_item.Whetstone(env.realm, 1))
	buyer.gold.update(10)
	obs, *_ = env.step({})
	slot = next(i.slot for i in snapshot(env, 1, obs).inventory if i.name == "whetstone")
	obs, *_ = env.step({1: {"Sell": {"InventoryItem": slot, "Price": 1}}})
	seller.inventory.receive(nmmo_item.Whetstone(env.realm, 1))  # joins the listed stack
	obs, *_ = env.step({})
	row = snapshot(env, 2, obs).market[0].index
	obs, *_ = env.step({2: {"Buy": {"MarketItem": row}}})
	assert [(s.price, s.sold, s.unsold) for s in snapshot(env, 1, obs).sales] == [(2, 1, 0)]


def test_sales_cache_does_not_leak_across_reset(tmp_path):
	env, _ = make_small_game(tmp_path)
	seller = env.realm.players[1]
	seller.inventory.receive(nmmo_item.Ration(env.realm, 1))
	obs, *_ = env.step({})
	slot = next(i.slot for i in snapshot(env, 1, obs).inventory if i.name == "ration")
	obs, *_ = env.step({1: {"Sell": {"InventoryItem": slot, "Price": 1}}})
	for _ in range(C.LISTING_TICKS):
		obs, *_ = env.step({})
	assert snapshot(env, 1, obs).sales == (Sale(16, 1, 2, 0, 1),)
	old_tick = env.realm.tick

	obs, *_ = env.reset(seed=2, make_task_fn=lambda: make_tasks(env))
	while env.realm.tick < old_tick:
		obs, *_ = env.step({})
	assert env.realm.tick == old_tick
	assert snapshot(env, 1, obs).sales == ()
