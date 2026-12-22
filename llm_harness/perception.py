"""Compile a Neural MMO observation into the ``state`` a decision model reads.

Pure: every function here takes plain dataclasses and returns strings, tuples
or JSON-ready dicts. The nmmo-specific extraction lives in
``llm_harness.adapter`` so this module stays importable in the fast test lane
(no nmmo, torch or transformers).

The state is deliberately lossy. A 15x15 map, 100 entities, 12 inventory slots
and 384 market rows do not fit in a useful context window; the compiler keeps
what a player needs to choose one action this tick.

``to_state`` is the production path: a nested dict with the names the
questions point at (``you.health``, ``legal.move``, ``task.text``).
``render_prompt`` is the same information as prose, for humans reading a log.
"""

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass

from llm_harness import constants as C

DIRECTIONS = ("north", "south", "east", "west", "stay")
# (row, col) change for each move; north is up the map
DIRECTION_STEPS = {
	"north": (-1, 0),
	"south": (1, 0),
	"east": (0, 1),
	"west": (0, -1),
}
STYLES = ("melee", "range", "mage")

MAP_RADIUS = 7
MAP_WIDTH = 2 * MAP_RADIUS + 1

# Single material table: (material id, glyph, name), in the order counts are listed.
MATERIALS = (
	(C.VOID, "_", "void"),
	(C.WATER, "~", "water"),
	(C.GRASS, ".", "grass"),
	(C.SCRUB, "%", "scrub"),
	(C.FOLIAGE, "f", "foliage"),
	(C.STONE, "#", "stone"),
	(C.SLAG, "s", "slag"),
	(C.ORE, "o", "ore"),
	(C.STUMP, "u", "stump"),
	(C.TREE, "*", "tree"),
	(C.FRAGMENT, "d", "fragment"),
	(C.CRYSTAL, "C", "crystal"),
	(C.WEEDS, "w", "weeds"),
	(C.HERB, "h", "herb"),
	(C.FISH, "F", "fish"),
	(C.OCEAN, "=", "ocean"),
)

# material id -> one character; the ids are pinned against nmmo by the constants test
GLYPHS = {material: glyph for material, glyph, _ in MATERIALS}
MATERIAL_ORDER = tuple(name for _, _, name in MATERIALS)
MATERIAL_GLYPHS = {name: glyph for _, glyph, name in MATERIALS}
GLYPH_NAMES = {glyph: name for _, glyph, name in MATERIALS} | {"@": "you", "?": "unknown"}

# Display order for the dynamic legend; the ocean groups with the other water glyphs.
MAP_GLYPH_ORDER = (
	"_",
	"~",
	"=",
	".",
	"%",
	"f",
	"#",
	"s",
	"o",
	"u",
	"*",
	"d",
	"C",
	"w",
	"h",
	"F",
	"?",
)

# nmmo.systems.item.ITEM_TYPE_ID -> name. Keep in sync with item.py.
ITEM_NAMES = {
	2: "hat",
	3: "top",
	4: "bottom",
	5: "spear",
	6: "bow",
	7: "wand",
	8: "rod",
	9: "gloves",
	10: "pickaxe",
	11: "axe",
	12: "chisel",
	13: "whetstone",
	14: "arrow",
	15: "runes",
	16: "ration",
	17: "potion",
}
RATION = "ration"
POTION = "potion"


@dataclass(frozen=True)
class Entity:
	"""One row of the observation's entity array.

	``index`` is the row index, which is what Attack/Give/GiveGold targets take.
	It is not the entity id.
	"""

	index: int
	entity_id: int
	kind: str
	dr: int
	dc: int
	health: int
	food: int
	water: int
	item_level: int
	# Filled by the adapter for NPCs; 0 when unknown. npc_type is constants.NPC_TYPES' key,
	# level the highest combat skill, and dmg_out/dmg_in one hit each way right now.
	npc_type: int = 0
	level: int = 0
	dmg_out: int = 0
	dmg_in: int = 0

	@property
	def distance(self) -> int:
		"""Chebyshev distance in tiles."""
		return max(abs(self.dr), abs(self.dc))


@dataclass(frozen=True)
class Item:
	"""One inventory slot. ``listed_price`` is what it is for sale at, 0 when not listed."""

	slot: int
	type_id: int
	level: int
	quantity: int
	equipped: bool
	listed_price: int = 0

	@property
	def name(self) -> str:
		"""Human-readable item type."""
		return ITEM_NAMES.get(self.type_id, f"item{self.type_id}")


@dataclass(frozen=True)
class Sale:
	"""How the agent's finished listings of one item at one price went."""

	type_id: int
	level: int
	price: int
	sold: int
	unsold: int


@dataclass(frozen=True)
class Listing:
	"""One affordable market row."""

	index: int
	type_id: int
	level: int
	price: int

	@property
	def name(self) -> str:
		"""Human-readable item type."""
		return ITEM_NAMES.get(self.type_id, f"item{self.type_id}")


@dataclass(frozen=True)
class Option:
	"""One legal action, addressed by a short stable id."""

	option_id: str
	head: str
	args: dict[str, int]


@dataclass(frozen=True)
class Snapshot:
	"""Everything the prompt compiler needs from one agent's observation."""

	agent_id: int
	tick: int
	horizon: int
	health: int
	food: int
	water: int
	gold: int
	task_text: str
	task_progress: float
	task_completed: bool
	reward: float
	tiles: tuple[int, ...]
	entities: tuple[Entity, ...]
	inventory: tuple[Item, ...]
	market: tuple[Listing, ...]
	options: tuple[Option, ...]
	history: tuple[str, ...] = ()
	sales: tuple[Sale, ...] = ()
	held_style: str = "melee"  # the held weapon's attack style; melee for bare hands or a tool


def usable_items(snapshot: Snapshot) -> list[Item]:
	"""Inventory items whose Use is on the legal menu this tick."""
	slots = {option.args["InventoryItem"] for option in snapshot.options if option.head == "Use"}
	return [item for item in snapshot.inventory if item.slot in slots]


def offset_text(dr: int, dc: int) -> str:
	return f"offset ({dr:+d},{dc:+d})"


def describe_entity(entity: Entity) -> str:
	"""One line naming an entity; NPCs the adapter filled also get type, level and damage."""
	kind = C.NPC_TYPES.get(entity.npc_type)
	name = f"{kind} npc level {entity.level}" if kind else entity.kind
	text = (
		f"{name} at distance {entity.distance}, {offset_text(entity.dr, entity.dc)}, "
		f"health {entity.health}, item level {entity.item_level}"
	)
	return f"{text}, you deal {entity.dmg_out}, it deals {entity.dmg_in}" if kind else text


def describe_item(item: Item) -> str:
	"""One line naming an inventory item."""
	suffix = ", equipped" if item.equipped else ""
	if item.listed_price:
		suffix += f", listed for {item.listed_price} gold"
	return f"{item.name} level {item.level}, quantity {item.quantity}{suffix}"


def describe_listing(listing: Listing) -> str:
	"""One line naming a market listing and its price."""
	return f"{listing.name} level {listing.level} for {listing.price} gold"


def render_map(tiles: tuple[int, ...]) -> str:
	"""Draw the 15x15 window with ``@`` at the agent's own tile."""
	expected = MAP_WIDTH * MAP_WIDTH
	if len(tiles) != expected:
		raise ValueError(f"render_map expects {expected} material ids, got {len(tiles)}")

	lines = []
	for row in range(MAP_WIDTH):
		chars = []
		for col in range(MAP_WIDTH):
			if row == MAP_RADIUS and col == MAP_RADIUS:
				chars.append("@")
			else:
				chars.append(GLYPHS.get(int(tiles[row * MAP_WIDTH + col]), "?"))
		lines.append("".join(chars))
	return "\n".join(lines)


def _glyph_name(glyph: str) -> str:
	return GLYPH_NAMES.get(glyph, glyph)


def _map_legend(rows: Sequence[str]) -> str:
	present = {glyph for row in rows for glyph in row}
	symbols = [glyph for glyph in MAP_GLYPH_ORDER if glyph in present]
	return "@=you " + " ".join(f"{glyph}={_glyph_name(glyph)}" for glyph in symbols)


def _map_counts(counter: dict[str, int]) -> str:
	counts = [
		f"{name} {counter[MATERIAL_GLYPHS[name]]}"
		for name in MATERIAL_ORDER
		if counter.get(MATERIAL_GLYPHS[name], 0) > 0
	]
	if counter.get("?", 0) > 0:
		counts.append(f"unknown {counter['?']}")
	return ", ".join(counts) or "none"


def _direction_text(dr: int, dc: int) -> str:
	parts = []
	if dr < 0:
		parts.append(f"north {abs(dr)}")
	elif dr > 0:
		parts.append(f"south {abs(dr)}")
	if dc < 0:
		parts.append(f"west {abs(dc)}")
	elif dc > 0:
		parts.append(f"east {abs(dc)}")
	return " ".join(parts) or "here 0"


def _map_facts(rows: Sequence[str]) -> list[str]:
	"""Derived spatial facts the model reads after the grid."""
	directions = (("north", -1, 0), ("east", 0, 1), ("south", 1, 0), ("west", 0, -1))
	adjacent = ", ".join(
		f"{name}={_glyph_name(rows[MAP_RADIUS + dr][MAP_RADIUS + dc])}"
		for name, dr, dc in directions
	)
	diagonals = (
		("northeast", -1, 1),
		("southeast", 1, 1),
		("southwest", 1, -1),
		("northwest", -1, -1),
	)
	diagonal_text = ", ".join(
		f"{name}={_glyph_name(rows[MAP_RADIUS + dr][MAP_RADIUS + dc])}"
		for name, dr, dc in diagonals
	)

	positions: dict[str, list[tuple[int, int]]] = {}
	for row, line in enumerate(rows):
		for col, glyph in enumerate(line):
			if glyph != "@":
				positions.setdefault(glyph, []).append((row - MAP_RADIUS, col - MAP_RADIUS))
	nearest: list[str] = []
	for glyph in [MATERIAL_GLYPHS[name] for name in MATERIAL_ORDER] + ["?"]:
		points = positions.get(glyph)
		if not points:
			continue
		dr, dc = min(
			points,
			key=lambda point: (abs(point[0]) + abs(point[1]), abs(point[0]), abs(point[1])),
		)
		nearest.append(f"{_glyph_name(glyph)} {_direction_text(dr, dc)}")

	row_counts: dict[str, int] = {}
	for col, glyph in enumerate(rows[MAP_RADIUS]):
		if col != MAP_RADIUS:
			row_counts[glyph] = row_counts.get(glyph, 0) + 1
	column_counts: dict[str, int] = {}
	for row in range(MAP_WIDTH):
		if row != MAP_RADIUS:
			glyph = rows[row][MAP_RADIUS]
			column_counts[glyph] = column_counts.get(glyph, 0) + 1
	totals: dict[str, int] = {}
	for row in rows:
		for glyph in row:
			if glyph != "@":
				totals[glyph] = totals.get(glyph, 0) + 1

	two_away = ", ".join(
		f"{name}={_glyph_name(rows[MAP_RADIUS + 2 * dr][MAP_RADIUS + 2 * dc])}"
		for name, dr, dc in directions
	)
	corners = (
		("top-left", rows[0][0]),
		("top-right", rows[0][MAP_WIDTH - 1]),
		("bottom-left", rows[MAP_WIDTH - 1][0]),
		("bottom-right", rows[MAP_WIDTH - 1][MAP_WIDTH - 1]),
	)
	corner_text = ", ".join(f"{name}={_glyph_name(glyph)}" for name, glyph in corners)
	nearest_text = ", ".join(nearest)

	return [
		f"Directly adjacent to @: {adjacent}.",
		f"Diagonally adjacent to @: {diagonal_text}.",
		f"Same row as @ (excluding @; zero counts omitted): {_map_counts(row_counts)}.",
		f"Nearest from @: {nearest_text}.",
		f"Same column as @ (excluding @; zero counts omitted): {_map_counts(column_counts)}.",
		f"On the whole map: {_map_counts(totals)}.",
		f"2 tiles from @: {two_away}.",
		f"Corners: {corner_text}.",
	]


def render_map_state(tiles: tuple[int, ...]) -> str:
	"""Render the compact single-string map: legend, 15x15 grid and 8 fact lines."""
	rows = render_map(tiles).splitlines()
	return "\n".join([_map_legend(rows), *rows, *_map_facts(rows)])


def standing_glyph(tiles: tuple[int, ...]) -> str:
	"""The glyph of the tile the agent stands on, which ``render_map`` hides under ``@``.

	A plan runner reads that tile from the raw observation; a threshold state
	that only carries the map sees ``@`` there and cannot tell foliage from
	grass, so the state has to say it.
	"""
	expected = MAP_WIDTH * MAP_WIDTH
	if len(tiles) != expected:
		raise ValueError(f"standing_glyph expects {expected} material ids, got {len(tiles)}")
	return GLYPHS.get(int(tiles[MAP_RADIUS * MAP_WIDTH + MAP_RADIUS]), "?")


def render_entities(entities: tuple[Entity, ...], limit: int = 20) -> str:
	"""List entities nearest first, with the action-target index."""
	if not entities:
		return "none in view"
	rows = []
	for entity in entities[:limit]:
		rows.append(
			f"[{entity.index}] {entity.kind} d=({entity.dr:+d},{entity.dc:+d}) "
			f"hp={entity.health} food={entity.food} water={entity.water} "
			f"lvl={entity.item_level}"
		)
	return "\n".join(rows)


def render_inventory(inventory: tuple[Item, ...]) -> str:
	"""List inventory slots with the slot index used by Use/Sell/Destroy."""
	if not inventory:
		return "empty"
	rows = []
	for item in inventory:
		suffix = " (equipped)" if item.equipped else ""
		if item.listed_price:
			suffix += f" (listed for {item.listed_price}g)"
		rows.append(f"[{item.slot}] {item.name} lvl={item.level} qty={item.quantity}{suffix}")
	return "\n".join(rows)


def render_market(market: tuple[Listing, ...], gold: int, limit: int = 8) -> str:
	"""List the cheapest affordable listings with their buy index."""
	affordable = sorted(
		(listing for listing in market if listing.price <= gold),
		key=lambda listing: (listing.price, listing.index),
	)
	if not affordable:
		return "nothing you can afford"
	rows = [
		f"[{listing.index}] {listing.name} lvl={listing.level} price={listing.price}g"
		for listing in affordable[:limit]
	]
	return "\n".join(rows)


def render_options(options: tuple[Option, ...]) -> str:
	"""List legal option ids, one per line."""
	if not options:
		return "(none; the environment will apply Stay)"
	return "\n".join(option.option_id for option in options)


def render_prompt(snapshot: Snapshot) -> str:
	"""Compile one tick of one agent into a prompt."""
	task = snapshot.task_text.strip() or "(no task assigned)"
	progress = f"{snapshot.task_progress:.0%}"
	state = "complete" if snapshot.task_completed else f"progress {progress}"
	history = "\n".join(snapshot.history[-6:]) or "none"

	return f"""Neural MMO, tick {snapshot.tick}/{snapshot.horizon}, agent {snapshot.agent_id}.
Goal: {task} [{state}]
Vitals: health={snapshot.health} food={snapshot.food} water={snapshot.water} gold={snapshot.gold}
Reward last tick: {snapshot.reward:+.3f}

Local map (15x15):
{render_map_state(snapshot.tiles)}

Entities (bracket = target index for attack/give; d = offset from you):
{render_entities(snapshot.entities)}

Inventory (bracket = slot index for use/sell/destroy/give):
{render_inventory(snapshot.inventory)}

Market (bracket = buy index; only listings you can afford):
{render_market(snapshot.market, snapshot.gold)}

Last actions:
{history}

Legal actions (one per head per tick):
{render_options(snapshot.options)}

Respond with JSON only: {{"actions": ["<option id>", ...]}}. Use [] to stay put."""


def is_full_product(rows: Iterable[Sequence[Hashable]]) -> bool:
	"""True when ``rows`` are the distinct Cartesian product of their columns."""
	rows = [tuple(row) for row in rows]
	if not rows:
		return False
	columns = len(rows[0])
	if any(len(row) != columns for row in rows) or len(set(rows)) != len(rows):
		return False
	combinations = 1
	for index in range(columns):
		combinations *= len({row[index] for row in rows})
	return combinations == len(rows)


def _require_product(head: str, group: Sequence[Option]) -> None:
	"""Reject a factored group that does not offer every combination of its parts."""
	if not is_full_product(option.option_id.split(":")[1:] for option in group):
		raise ValueError(f"{head} options must cover the full product of their parts")


def legal_view(options: tuple[Option, ...]) -> dict:
	"""The legal menu, grouped the way the questions ask about it.

	One representation feeds both ``to_state`` and ``llm_harness.questions``,
	so the state the model reads and the criteria it answers cannot drift.
	Attack, sell, give and give-gold are full products of independent details,
	so they are listed as their target/slot/price/style values rather than every
	combination; a non-product menu raises because the questions cannot express
	it. Empty groups are omitted: a question is only asked when it has options.
	"""
	view: dict[str, object] = {}
	move = [option.option_id.split(":")[1] for option in options if option.head == "Move"]
	if move:
		view["move"] = move

	attacks = [option for option in options if option.head == "Attack"]
	if attacks:
		_require_product("attack", attacks)
		targets = sorted({option.args["Target"] for option in attacks})
		styles = sorted({option.option_id.split(":")[2] for option in attacks})
		view["attack_targets"] = targets
		view["attack_styles"] = styles

	use = [option.args["InventoryItem"] for option in options if option.head == "Use"]
	if use:
		view["use"] = use

	destroy = [option.args["InventoryItem"] for option in options if option.head == "Destroy"]
	if destroy:
		view["destroy"] = destroy

	sell = [option for option in options if option.head == "Sell"]
	if sell:
		_require_product("sell", sell)
		view["sell"] = {
			"slots": sorted({option.args["InventoryItem"] for option in sell}),
			"gold": sorted({int(option.option_id.split(":")[2]) for option in sell}),
		}

	buy = [option.args["MarketItem"] for option in options if option.head == "Buy"]
	if buy:
		view["buy"] = buy

	give = [option for option in options if option.head == "Give"]
	if give:
		_require_product("give", give)
		view["give"] = {
			"slots": sorted({option.args["InventoryItem"] for option in give}),
			"targets": sorted({option.args["Target"] for option in give}),
		}

	give_gold = [option for option in options if option.head == "GiveGold"]
	if give_gold:
		_require_product("give_gold", give_gold)
		view["give_gold"] = {
			"targets": sorted({option.args["Target"] for option in give_gold}),
			"gold": sorted({int(option.option_id.split(":")[2]) for option in give_gold}),
		}

	return view


def without_legal(state: dict) -> dict:
	"""Return a shallow copy of ``state`` without the ``legal`` action menu."""
	return {key: value for key, value in state.items() if key != "legal"}


def to_state(snapshot: Snapshot, *, entity_limit: int = 20) -> dict:
	"""Build the JSON ``state`` for a System One request.

	The result is ``json.dumps``-able and uses the names the questions point
	at, so ``instructions`` can say ``you.health`` or ``legal.move`` and mean
	it. Task text is carried out of band: the observation only has its
	embedding, never the words.
	"""
	return {
		"tick": snapshot.tick,
		"horizon": snapshot.horizon,
		"ticks_left": max(snapshot.horizon - snapshot.tick, 0),
		"you": {
			"agent_id": snapshot.agent_id,
			"health": snapshot.health,
			"food": snapshot.food,
			"water": snapshot.water,
			"gold": snapshot.gold,
			"tile": standing_glyph(snapshot.tiles),
		},
		"task": {
			"text": snapshot.task_text.strip(),
			"progress": round(float(snapshot.task_progress), 3),
			"complete": bool(snapshot.task_completed),
		},
		"reward_last_tick": round(float(snapshot.reward), 3),
		"map": render_map_state(snapshot.tiles),
		"entities": [entity_state(entity) for entity in snapshot.entities[:entity_limit]],
		"inventory": [item_state(item) for item in snapshot.inventory],
		"market": [listing_state(listing) for listing in snapshot.market],
		"your_sales": [sale_state(sale) for sale in snapshot.sales],
		"legal": legal_view(snapshot.options),
		"history": list(snapshot.history[-8:]),
	}


def entity_state(entity: Entity) -> dict:
	return {
		"target": entity.index,
		"kind": entity.kind,
		"distance": entity.distance,
		"dr": entity.dr,
		"dc": entity.dc,
		"health": entity.health,
		"food": entity.food,
		"water": entity.water,
		"item_level": entity.item_level,
	}


def item_state(item: Item) -> dict:
	"""The JSON shape of one inventory item, shared by ``to_state`` and ``frame``.
	``listed_for`` is there only while the item is on the market."""
	listed = {"listed_for": item.listed_price} if item.listed_price else {}
	return {
		"slot": item.slot,
		"item": item.name,
		"level": item.level,
		"quantity": item.quantity,
		"equipped": item.equipped,
		**listed,
	}


def sale_state(sale: Sale) -> dict:
	"""The JSON shape of one row of the sales record."""
	return {
		"item": ITEM_NAMES.get(sale.type_id, f"item{sale.type_id}"),
		"level": sale.level,
		"price": sale.price,
		"sold": sale.sold,
		"unsold": sale.unsold,
	}


def listing_state(listing: Listing) -> dict:
	"""The JSON shape of one market listing, shared by ``to_state`` and ``frame``."""
	return {
		"buy_index": listing.index,
		"item": listing.name,
		"level": listing.level,
		"price": listing.price,
	}
