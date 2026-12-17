import base64
import struct
import zlib

from llm_harness_fixtures import make_snapshot, make_tiles

from llm_harness import constants as C
from llm_harness.perception import MAP_RADIUS, MAP_WIDTH, Entity
from llm_harness.vision import (
	CLASSES,
	HOSTILE_COLOR,
	IMAGE_LEGEND,
	PLAYER_COLOR,
	TILE_PX,
	material_color,
	render_map_image,
	to_data_uri,
)


def _decode_png_rgba(data: bytes) -> tuple[int, int, bytes]:
	"""Decode a PNG into (width, height, raw RGBA bytes)."""
	assert data[:4] == b"\x89PNG", "not a PNG"
	pos = 8
	width = height = 0
	idat = bytearray()
	while pos < len(data):
		(length,) = struct.unpack(">I", data[pos : pos + 4])
		ctype = data[pos + 4 : pos + 8]
		chunk_data = data[pos + 8 : pos + 8 + length]
		pos += 8 + length + 4
		if ctype == b"IHDR":
			width, height = struct.unpack(">II", chunk_data[:8])
		elif ctype == b"IDAT":
			idat.extend(chunk_data)
		elif ctype == b"IEND":
			break
	raw = zlib.decompress(bytes(idat))
	stride = width * 4
	rgba = bytearray()
	for y in range(height):
		start = y * (stride + 1) + 1
		rgba.extend(raw[start : start + stride])
	return width, height, bytes(rgba)


def _pixel(rgba: bytes, width: int, x: int, y: int) -> tuple[int, int, int, int]:
	idx = (y * width + x) * 4
	return tuple(rgba[idx : idx + 4])


def _tile_center(tile_px: int, row: int, col: int) -> tuple[int, int]:
	return int((col + 0.5) * tile_px), int((row + 0.5) * tile_px)


def test_png_magic_bytes():
	png = render_map_image(make_snapshot())
	assert png[:4] == b"\x89PNG"


def test_image_dimensions():
	png = render_map_image(make_snapshot())
	width, height, _ = _decode_png_rgba(png)
	assert width == MAP_WIDTH * TILE_PX
	assert height == MAP_WIDTH * TILE_PX


def test_all_void_renders_without_error():
	tiles = tuple([C.VOID] * (MAP_WIDTH * MAP_WIDTH))
	png = render_map_image(make_snapshot(tiles=tiles, entities=()))
	assert png[:4] == b"\x89PNG"
	width, height, _ = _decode_png_rgba(png)
	assert width == MAP_WIDTH * TILE_PX
	assert height == MAP_WIDTH * TILE_PX


def test_distinct_tile_colors():
	tile_px = TILE_PX
	for material in (C.WATER, C.GRASS, C.STONE):
		tiles = make_tiles({(1, 1): material})
		png = render_map_image(make_snapshot(tiles=tiles, entities=()))
		_, _, rgba = _decode_png_rgba(png)
		px, py = _tile_center(tile_px, MAP_RADIUS + 1, MAP_RADIUS + 1)
		color = _pixel(rgba, MAP_WIDTH * tile_px, px, py)
		expected = material_color(material)
		assert color[:3] == expected, f"material {material}: got {color[:3]}, want {expected}"


def test_water_grass_stone_produce_different_bytes():
	tiles_w = make_tiles({(0, 0): C.WATER})
	tiles_g = make_tiles({(0, 0): C.GRASS})
	tiles_s = make_tiles({(0, 0): C.STONE})
	png_w = render_map_image(make_snapshot(tiles=tiles_w, entities=()))
	png_g = render_map_image(make_snapshot(tiles=tiles_g, entities=()))
	png_s = render_map_image(make_snapshot(tiles=tiles_s, entities=()))
	assert png_w != png_g
	assert png_w != png_s
	assert png_g != png_s


def test_entity_marker_positions():
	tile_px = TILE_PX
	width = MAP_WIDTH * tile_px
	hostile = Entity(0, 99, "npc", 1, 2, 40, 100, 100, 1, npc_type=3)
	player = Entity(1, 88, "player", -1, -1, 90, 50, 50, 2)
	png = render_map_image(make_snapshot(tiles=make_tiles(), entities=(hostile, player)))
	_, _, rgba = _decode_png_rgba(png)
	# hostile NPC at offset (1, 2) → tile (8, 9)
	hx, hy = _tile_center(tile_px, MAP_RADIUS + 1, MAP_RADIUS + 2)
	assert _pixel(rgba, width, hx, hy)[:3] == HOSTILE_COLOR
	# player at offset (-1, -1) → tile (6, 6)
	px, py = _tile_center(tile_px, MAP_RADIUS - 1, MAP_RADIUS - 1)
	assert _pixel(rgba, width, px, py)[:3] == PLAYER_COLOR
	# self cross at center
	cx, cy = _tile_center(tile_px, MAP_RADIUS, MAP_RADIUS)
	assert _pixel(rgba, width, cx, cy)[:3] == (255, 255, 255)


def test_entities_change_output():
	empty = render_map_image(make_snapshot(entities=()))
	hostile = Entity(0, 99, "npc", 1, 2, 40, 100, 100, 1, npc_type=3)
	with_ents = render_map_image(make_snapshot(tiles=make_tiles(), entities=(hostile,)))
	assert empty != with_ents


def test_every_material_has_a_class():
	classified = {m for _name, _word, _rgb, materials in CLASSES for m in materials}
	assert classified == set(range(16))


def test_class_colours_are_distinct_and_named_in_legend():
	colours = [rgb for _name, _word, rgb, _m in CLASSES]
	assert len(set(colours)) == len(colours)
	for name, word, _rgb, _m in CLASSES:
		assert f"{word}={name}" in IMAGE_LEGEND


def test_gridline_is_darker_shade_on_tile_edge():
	tiles = make_tiles({(1, 1): C.WATER})
	_, _, rgba = _decode_png_rgba(render_map_image(make_snapshot(tiles=tiles, entities=())))
	x = (MAP_RADIUS + 1) * TILE_PX + TILE_PX // 2
	edge = _pixel(rgba, MAP_WIDTH * TILE_PX, x, (MAP_RADIUS + 1) * TILE_PX)
	assert edge[:3] == tuple(v * 3 // 4 for v in material_color(C.WATER))


def test_no_grid_fills_whole_tile():
	tiles = make_tiles({(1, 1): C.WATER})
	png = render_map_image(make_snapshot(tiles=tiles, entities=()), grid=False)
	_, _, rgba = _decode_png_rgba(png)
	corner = (MAP_RADIUS + 1) * TILE_PX
	assert _pixel(rgba, MAP_WIDTH * TILE_PX, corner, corner)[:3] == material_color(C.WATER)


def test_data_uri_round_trips():
	png = render_map_image(make_snapshot())
	uri = to_data_uri(png)
	assert uri.startswith("data:image/png;base64,")
	assert base64.b64decode(uri.split(",", 1)[1]) == png
