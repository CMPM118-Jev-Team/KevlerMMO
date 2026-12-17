"""Extract a plain ``Snapshot`` from a live nmmo environment.

With ``env`` and ``combat``, one of the modules in ``llm_harness`` that import
nmmo. Keep prompt and action logic in the pure modules so the fast lane can test it without the
simulator.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from nmmo.core.tile import TileState
from nmmo.lib.event_code import EventCode
from nmmo.systems.item import ItemState

from llm_harness.actions import options_from_masks
from llm_harness.combat import preview_damage
from llm_harness.constants import LISTING_TICKS, NPC_TYPES
from llm_harness.perception import STYLES, Entity, Item, Listing, Sale, Snapshot
from llm_harness.task_text import describe_task

TILE_COLS = TileState.State.attr_name_to_col
ITEM_COLS = ItemState.State.attr_name_to_col


@dataclass
class _Listing:
	"""One LIST_ITEM event and whether a matching BUY_ITEM has closed it."""

	seller: int
	tick: int
	type_id: int
	level: int
	quantity: int
	price: int
	sold: bool = False


def snapshot(
	env,
	agent_id: int,
	observations: dict,
	*,
	task_text: str | None = None,
	task_progress: float | None = None,
	task_completed: bool | None = None,
	reward: float = 0.0,
	history: Sequence[str] = (),
) -> Snapshot:
	"""Build a Snapshot from one agent's observation.

	``observations`` is the dict returned by ``env.reset``/``env.step``. ``env``
	is used for the named ``env.obs[agent_id]`` helpers, which avoid hard-coding
	the entity and item column layouts here, and for the live entities that the
	damage preview needs.

	The task sentence, progress and completion come from the agent's own task in
	``env.agent_task_map`` unless given; ``reward`` is what the agent got on the
	previous step, which only the caller of ``env.step`` knows.
	"""
	view = env.obs[agent_id]
	me = view.entity(agent_id)
	if me is None:
		raise ValueError(f"agent {agent_id} is not in its own observation; it is probably dead")

	agent_obs = observations[agent_id]
	me_live = env.realm.players.get(int(me.id))
	held = _held_style(me_live.equipment.held.item) if me_live else "melee"
	entities = _entities(env, view, me)
	gold = int(me.gold)
	market = _market(view, gold, int(me.id))
	task = _task(env, agent_id)
	if task_text is None:
		task_text = describe_task(*task_kind(task)) if task else ""
	if task_progress is None:
		task_progress = task.progress if task else 0.0
	if task_completed is None:
		task_completed = task.completed if task else False
	inventory = _inventory(view)
	options = options_from_masks(
		agent_obs["ActionTargets"],
		targets=[entity.index for entity in entities],
		market_rows=[listing.index for listing in market],
		item_kinds={
			i.slot: (i.type_id, i.level, i.quantity, i.equipped, i.listed_price) for i in inventory
		},
		listing_kinds={row.index: (row.type_id, row.level, row.price) for row in market},
	)

	return Snapshot(
		agent_id=int(agent_id),
		tick=int(agent_obs["CurrentTick"]),
		horizon=int(env.config.HORIZON),
		health=int(me.health),
		food=int(me.food),
		water=int(me.water),
		gold=gold,
		task_text=task_text,
		task_progress=float(task_progress),
		task_completed=bool(task_completed),
		reward=float(reward),
		tiles=_tiles(view),
		entities=entities,
		inventory=inventory,
		market=market,
		options=options,
		history=tuple(history),
		held_style=held,
		sales=_sales(env.realm, int(me.id)),
	)


def _task(env, agent_id: int):
	"""The agent's first task, or None without one."""
	tasks = getattr(env, "agent_task_map", {}).get(agent_id) or ()
	return tasks[0] if tasks else None


def task_kind(task) -> tuple[str, dict]:
	"""The predicate name and arguments of an nmmo task. ``task.name`` looks like
	``(Task_eval_fn:(EquipItem_(1,)_item:Hat_level:3_num_agent:1)_assignee:(1,))``;
	a task made from a plain function has ``eval_fn:my_function_assignee:`` instead.
	``spec_name`` is None for nmmo's default task, so it is not used."""
	name = task.name.split("eval_fn:", 1)[-1]
	kind = name[1:].split("_(")[0] if name.startswith("(") else name.split("_assignee:")[0]
	return kind, dict(task.kwargs)


def _tiles(view) -> tuple[int, ...]:
	"""Material ids from the cached window array, row-major."""
	column = TILE_COLS["material_id"]
	return tuple(int(value) for value in view.tiles[:, column])


def _entities(env, view, me) -> tuple[Entity, ...]:
	me_live = env.realm.players.get(int(me.id))
	entities = []
	for index, entity_id in enumerate(view.entities.ids):
		if entity_id == 0:
			continue
		entity = view.entity(int(entity_id))
		if entity is None:
			continue
		kind = (
			"you" if int(entity.id) == int(me.id) else ("player" if entity.npc_type == 0 else "npc")
		)
		npc = env.realm.npcs.get(int(entity.id)) if kind == "npc" else None
		entities.append(
			Entity(
				index=index,
				entity_id=int(entity.id),
				kind=kind,
				dr=int(entity.row) - int(me.row),
				dc=int(entity.col) - int(me.col),
				health=int(entity.health),
				food=int(entity.food),
				water=int(entity.water),
				item_level=int(entity.item_level),
				**(_combat(env.config, me_live, npc, entity) if npc and me_live else {}),
			)
		)
	entities.sort(key=lambda entity: (entity.distance, entity.entity_id))
	return tuple(entities)


def _combat(config, me, npc, row) -> dict:
	"""An NPC's type, highest combat level and one hit's damage each way.

	The observation has no damage, so it is previewed on the live entities with the same
	arithmetic as a real hit. A passive NPC never attacks, so its damage to us is 0.
	"""
	npc_type = int(row.npc_type)
	hits_back = NPC_TYPES.get(npc_type) != "passive"
	their_style = npc.skills.style.__name__.lower()
	return {
		"npc_type": npc_type,
		"level": max(int(getattr(row, f"{style}_level")) for style in STYLES),
		"dmg_out": preview_damage(config, me, npc, _held_style(me.equipment.held.item)),
		"dmg_in": preview_damage(config, npc, me, their_style) if hits_back else 0,
	}


def _held_style(item) -> str:
	"""The combat style the held weapon attacks with; melee for bare hands or a tool."""
	if item is None:
		return "melee"
	attack = {style: getattr(item, f"{style}_attack").val for style in STYLES}
	best = max(attack, key=attack.get)
	return best if attack[best] > 0 else "melee"


def _inventory(view) -> tuple[Item, ...]:
	if view.inventory is None:
		return ()
	items = []
	for slot in range(view.inventory.len):
		row = view.inventory.values[slot]
		items.append(
			Item(
				slot=slot,
				type_id=int(row[ITEM_COLS["type_id"]]),
				level=int(row[ITEM_COLS["level"]]),
				quantity=int(row[ITEM_COLS["quantity"]]),
				equipped=bool(row[ITEM_COLS["equipped"]]),
				listed_price=int(row[ITEM_COLS["listed_price"]]),
			)
		)
	return tuple(items)


def _market_history(realm):
	"""Incrementally index LIST_ITEM and BUY_ITEM events by seller.

	nmmo appends event rows and never removes them, so reading only rows added since the
	last call avoids rescanning the episode event log per tick. The cache is per realm and
	rebuilds when ``reset`` replaces the table's id allocator; a table expansion replaces
	``_data`` but keeps the allocator. A buy closes the latest listing of its item id only
	when the type, level, quantity, price and listing tick window all match.
	"""
	events, col = realm.datastore, realm.event_log.attr_to_col
	table = events.table("Event")
	allocator = table._id_allocator
	state = getattr(realm, "_llm_harness_market_history", None)
	if state is None or state["allocator"] is not allocator:
		state = {"allocator": allocator, "next_row": 1, "listings": {}, "latest": {}}
		realm._llm_harness_market_history = state

	# Event rows get sequential ids from 1 and are never deleted, so this is the last
	# allocated row (0 before the first event).
	end = allocator.max_id - 1 - len(allocator.free)
	data = table._data
	for row_id in range(state["next_row"], end + 1):
		row = data[row_id]
		event = int(row[col["event"]])
		if event == EventCode.LIST_ITEM:
			listing = _Listing(
				seller=int(row[col["ent_id"]]),
				tick=int(row[col["tick"]]),
				type_id=int(row[col["item_type"]]),
				level=int(row[col["level"]]),
				quantity=int(row[col["quantity"]]),
				price=int(row[col["price"]]),
			)
			state["listings"].setdefault(listing.seller, []).append(listing)
			state["latest"][int(row[col["item_id"]])] = listing
		elif event == EventCode.BUY_ITEM:
			listing = state["latest"].get(int(row[col["item_id"]]))
			if listing is not None and not listing.sold and _matches_sale(listing, row, col):
				listing.sold = True
	state["next_row"] = max(state["next_row"], end + 1)
	return state["listings"]


def _matches_sale(listing: _Listing, row, col) -> bool:
	"""True when a BUY_ITEM row closes ``listing`` with matching fields in its window."""
	buy_tick = int(row[col["tick"]])
	return (
		1 <= buy_tick - listing.tick <= LISTING_TICKS
		and int(row[col["ent_id"]]) != listing.seller
		and int(row[col["item_type"]]) == listing.type_id
		and int(row[col["level"]]) == listing.level
		and int(row[col["quantity"]]) == listing.quantity
		and int(row[col["price"]]) == listing.price
	)


def _sales(realm, my_id: int, limit: int = 8) -> tuple[Sale, ...]:
	"""How the agent's finished listings went, counted per item, level and price, latest
	first. Read from nmmo's event log: a sale is a BUY_ITEM matching the listing while it
	was up. Buy executes before Sell in nmmo, so a listing cannot be bought on its own
	tick; buys must land at listing tick +1 through +LISTING_TICKS. Listings that are
	still up are left out."""
	listed = _market_history(realm).get(my_id, ())
	if not listed:
		return ()
	counts: dict[tuple[int, int, int], list[int]] = {}
	for listing in sorted(listed, key=lambda listing: -listing.tick):
		if not listing.sold and realm.tick - listing.tick < LISTING_TICKS:
			continue
		key = (listing.type_id, listing.level, listing.price)
		counts.setdefault(key, [0, 0])[0 if listing.sold else 1] += 1
	return tuple(Sale(*key, *count) for key, count in list(counts.items())[:limit])


def _market(view, gold: int, my_id: int, limit: int = 12) -> tuple[Listing, ...]:
	"""The cheapest listings the agent can buy: affordable, and not its own."""
	if view.market is None:
		return ()
	listings = []
	for index in range(view.market.len):
		row = view.market.values[index]
		price = int(row[ITEM_COLS["listed_price"]])
		if price <= 0 or price > gold or int(row[ITEM_COLS["owner_id"]]) == my_id:
			continue
		listings.append(
			Listing(
				index=index,
				type_id=int(row[ITEM_COLS["type_id"]]),
				level=int(row[ITEM_COLS["level"]]),
				price=price,
			)
		)
	listings.sort(key=lambda listing: (listing.price, listing.index))
	return tuple(listings[:limit])
