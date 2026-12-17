"""Render a Snapshot's 15x15 map as a PNG image for vision-model input.

Pure stdlib: no Pillow, no numpy. The PNG is encoded with ``struct`` and
``zlib`` so the module stays importable in the fast test lane.

Materials are grouped into the classes an agent acts on, each with a colour far
from the others, because a model reading an image can only name colours it can
tell apart. Depleted resources (scrub, stump, slag, weeds, fragment) are drawn
as grass: nothing can be harvested there yet, and they are all walkable.
"""

import base64
import struct
import zlib
from io import BytesIO

from llm_harness import constants as C
from llm_harness.perception import MAP_RADIUS, MAP_WIDTH, Entity, Snapshot

# Provisional: plan step 0 measures the encoder's patch size and this follows it.
TILE_PX = 16
# Provisional, like TILE_PX: one token per 16 px patch plus one per row at 240x240.
IMAGE_TOKEN_ESTIMATE = 240

#: Reserved state key carrying the map image as a data URI. Image-capable clients pop it
#: before sending; text-only clients refuse a state that has it.
IMAGE_KEY = "_image"

# (class, colour word for the legend, RGB, materials)
CLASSES: tuple[tuple[str, str, tuple[int, int, int], tuple[int, ...]], ...] = (
	("out of bounds", "black", (0, 0, 0), (C.VOID,)),
	("water", "blue", (30, 90, 220), (C.WATER, C.OCEAN)),
	("fish", "cyan", (0, 200, 220), (C.FISH,)),
	(
		"grass",
		"light green",
		(150, 210, 110),
		(C.GRASS, C.SCRUB, C.STUMP, C.SLAG, C.WEEDS, C.FRAGMENT),
	),
	("foliage (food)", "dark green", (20, 110, 40), (C.FOLIAGE,)),
	("stone", "grey", (128, 128, 128), (C.STONE,)),
	("tree", "brown", (120, 70, 20), (C.TREE,)),
	("ore", "orange", (240, 140, 20), (C.ORE,)),
	("crystal", "purple", (150, 60, 220), (C.CRYSTAL,)),
	("herb", "pink", (240, 110, 190), (C.HERB,)),
)
_COLOR_BY_MATERIAL = {m: rgb for _name, _word, rgb, materials in CLASSES for m in materials}
UNKNOWN_COLOR = (0, 0, 0)

SELF_COLOR = (255, 255, 255)
PLAYER_COLOR = (255, 255, 255)
HOSTILE_COLOR = (220, 20, 20)
NPC_COLOR = (255, 230, 0)
OUTLINE_COLOR = (0, 0, 0)
BORDER_COLOR = (30, 30, 30)

IMAGE_LEGEND = (
	"Top-down 15x15 tiles, north up, one square per tile, you are the white cross "
	"at the centre. Tiles: "
	+ ", ".join(f"{word}={name}" for name, word, _rgb, _m in CLASSES)
	+ ". Creatures, drawn as black-outlined squares: white=other player, "
	"red=hostile NPC, yellow=other NPC."
)

_HOSTILE_NPC_TYPE = next(k for k, v in C.NPC_TYPES.items() if v == "hostile")


def material_color(material: int) -> tuple[int, int, int]:
	"""The RGB colour a material is drawn with."""
	return _COLOR_BY_MATERIAL.get(int(material), UNKNOWN_COLOR)


def render_map_image(snapshot: Snapshot, *, tile_px: int = TILE_PX, grid: bool = True) -> bytes:
	"""Render the 15x15 tile window as a PNG byte string."""
	width = MAP_WIDTH * tile_px
	buf = bytearray(width * width * 4)
	_fill_tiles(buf, snapshot.tiles, tile_px, width, grid)
	_draw_entities(buf, snapshot.entities, tile_px, width)
	_draw_border(buf, width, width)
	return _png_encode(buf, width, width)


def to_data_uri(png: bytes) -> str:
	"""Wrap PNG bytes as a ``data:`` URI, the form chat APIs take inline."""
	return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _fill_tiles(
	buf: bytearray, tiles: tuple[int, ...], tile_px: int, width: int, grid: bool
) -> None:
	for row in range(MAP_WIDTH):
		for col in range(MAP_WIDTH):
			r, g, b = material_color(tiles[row * MAP_WIDTH + col])
			fill = bytes((r, g, b, 255))
			# Gridlines are a darker shade of the tile, on its top and left edges, so
			# the model can count tiles without a line colour of its own to explain.
			line = bytes((r * 3 // 4, g * 3 // 4, b * 3 // 4, 255)) if grid else fill
			body = line + fill * (tile_px - 1)
			for py in range(tile_px):
				start = ((row * tile_px + py) * width + col * tile_px) * 4
				buf[start : start + tile_px * 4] = line * tile_px if py == 0 else body


def _draw_entities(buf: bytearray, entities: tuple[Entity, ...], tile_px: int, width: int) -> None:
	centre = int((MAP_RADIUS + 0.5) * tile_px)
	_draw_cross(buf, centre, centre, tile_px, width)
	half = max(2, tile_px // 4)
	for ent in entities:
		if ent.kind == "you":
			continue
		row, col = MAP_RADIUS + ent.dr, MAP_RADIUS + ent.dc
		if not (0 <= row < MAP_WIDTH and 0 <= col < MAP_WIDTH):
			continue
		if ent.kind == "player":
			color = PLAYER_COLOR
		elif ent.npc_type == _HOSTILE_NPC_TYPE:
			color = HOSTILE_COLOR
		else:
			color = NPC_COLOR
		cx, cy = int((col + 0.5) * tile_px), int((row + 0.5) * tile_px)
		_fill_rect(buf, cx - half, cy - half, cx + half, cy + half, OUTLINE_COLOR, width)
		_fill_rect(buf, cx - half + 1, cy - half + 1, cx + half - 1, cy + half - 1, color, width)


def _draw_cross(buf: bytearray, cx: int, cy: int, tile_px: int, width: int) -> None:
	arm = max(2, tile_px // 2 - 2)
	thick = max(1, tile_px // 8)
	lo = -(thick // 2)
	_fill_rect(buf, cx - arm, cy + lo, cx + arm, cy + lo + thick, SELF_COLOR, width)
	_fill_rect(buf, cx + lo, cy - arm, cx + lo + thick, cy + arm, SELF_COLOR, width)


def _fill_rect(
	buf: bytearray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], width: int
) -> None:
	"""Fill the half-open pixel rectangle [x0, x1) x [y0, y1)."""
	row = bytes((*color, 255)) * (x1 - x0)
	for y in range(y0, y1):
		start = (y * width + x0) * 4
		buf[start : start + len(row)] = row


def _draw_border(buf: bytearray, width: int, height: int) -> None:
	_fill_rect(buf, 0, 0, width, 1, BORDER_COLOR, width)
	_fill_rect(buf, 0, height - 1, width, height, BORDER_COLOR, width)
	for y in range(height):
		_fill_rect(buf, 0, y, 1, y + 1, BORDER_COLOR, width)
		_fill_rect(buf, width - 1, y, width, y + 1, BORDER_COLOR, width)


def _png_encode(raw: bytearray, width: int, height: int) -> bytes:
	"""Encode an RGBA pixel buffer as a PNG byte string."""
	out = BytesIO()
	out.write(b"\x89PNG\r\n\x1a\n")
	_write_chunk(out, b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
	stride = width * 4
	scanlines = bytearray()
	for y in range(height):
		scanlines.append(0)
		scanlines.extend(raw[y * stride : (y + 1) * stride])
	_write_chunk(out, b"IDAT", zlib.compress(bytes(scanlines)))
	_write_chunk(out, b"IEND", b"")
	return out.getvalue()


def _write_chunk(out: BytesIO, ctype: bytes, data: bytes) -> None:
	out.write(struct.pack(">I", len(data)))
	out.write(ctype)
	out.write(data)
	out.write(struct.pack(">I", zlib.crc32(ctype + data)))
