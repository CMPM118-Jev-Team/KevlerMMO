"""The adapter's NPC fields (type, level, damage) in a small real game.

One game for the module: a hostile NPC beside player 1 (bare hands) and a passive one
beside player 2 (holding a wand), then a single step so both appear in the observations.
"""

import pytest

pytest.importorskip("nmmo")

import numpy as np
from llm_harness_fixtures import make_small_game
from nmmo.entity.npc import NPC
from nmmo.lib.event_code import EventCode
from nmmo.lib.event_log import EventState
from nmmo.systems import item as nmmo_item
from nmmo.task import base_predicates as bp
from nmmo.task.task_api import Task
from nmmo.task.task_spec import TaskSpec

from llm_harness import constants as C
from llm_harness.adapter import snapshot, task_kind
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


def record_market_event(
	realm, event, entity_id, tick, *, type_id, price, item_id, level=1, quantity=1
):
	row = EventState(realm.datastore)
	for name, value in {
		"recorded": 1,
		"ent_id": entity_id,
		"tick": tick,
		"event": event,
		"type": type_id,
		"level": level,
		"number": quantity,
		"gold": price,
		"target_ent": item_id,
	}.items():
		getattr(row, name).update(value)


def test_sales_match_buys_on_every_listing_field_and_only_the_latest_item_id(tmp_path):
	env, obs = make_small_game(tmp_path)
	while env.realm.tick < C.LISTING_TICKS + 2:
		obs, *_ = env.step({})
	assert snapshot(env, 1, obs).sales == ()  # seed the incremental cache
	realm = env.realm
	ration, whetstone = nmmo_item.Ration.ITEM_TYPE_ID, nmmo_item.Whetstone.ITEM_TYPE_ID
	listed = realm.tick - C.LISTING_TICKS - 1

	def listing(price, item_id, *, type_id=ration, level=1, quantity=1):
		record_market_event(
			realm,
			EventCode.LIST_ITEM,
			1,
			listed,
			type_id=type_id,
			level=level,
			quantity=quantity,
			price=price,
			item_id=item_id,
		)

	def buy(price, item_id, *, buyer=2, type_id=ration, level=1, quantity=1, tick=listed + 1):
		record_market_event(
			realm,
			EventCode.BUY_ITEM,
			buyer,
			tick,
			type_id=type_id,
			level=level,
			quantity=quantity,
			price=price,
			item_id=item_id,
		)

	listing(2, 101)
	buy(2, 101)
	listing(4, 102)
	buy(5, 102)  # wrong price
	listing(4, 103)
	buy(4, 103, type_id=whetstone)  # wrong type
	listing(4, 104, quantity=2)
	buy(4, 104)  # wrong quantity
	listing(4, 105, level=2)
	buy(4, 105)  # wrong level
	listing(6, 106)
	buy(6, 106, buyer=1)  # seller cannot buy their own listing
	listing(8, 107)
	buy(8, 107, tick=listed)  # same tick is outside the window
	listing(10, 108)
	buy(10, 108, tick=listed + C.LISTING_TICKS + 1)  # too late
	listing(12, 200)
	listing(14, 200)  # same item id reused; only the latest listing can sell
	buy(14, 200)
	counts = {
		(s.type_id, s.level, s.price): (s.sold, s.unsold) for s in snapshot(env, 1, obs).sales
	}
	assert counts == {
		(ration, 1, 2): (1, 0),
		(ration, 1, 4): (0, 3),
		(ration, 2, 4): (0, 1),
		(ration, 1, 6): (0, 1),
		(ration, 1, 8): (0, 1),
		(ration, 1, 10): (0, 1),
		(ration, 1, 12): (0, 1),
		(ration, 1, 14): (1, 0),
	}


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
