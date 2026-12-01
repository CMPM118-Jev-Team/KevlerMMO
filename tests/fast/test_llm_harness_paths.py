from llm_harness_fixtures import make_tiles

from llm_harness.constants import STONE, WATER
from llm_harness.paths import in_view, material_at, reachable
from llm_harness.perception import MAP_RADIUS, MAP_WIDTH


def test_open_ground_reaches_every_tile_in_manhattan_steps():
	steps = reachable(make_tiles())
	assert len(steps) == MAP_WIDTH * MAP_WIDTH
	assert steps[(0, 0)] == 0
	assert steps[(-3, 4)] == 7
	assert steps[(MAP_RADIUS, MAP_RADIUS)] == 2 * MAP_RADIUS


def test_walls_and_water_block_and_force_a_detour():
	wall = {(r, 1): STONE for r in range(-2, 3)} | {(0, -1): WATER}
	steps = reachable(make_tiles(wall))
	assert (0, 1) not in steps and (0, -1) not in steps
	assert steps[(0, 2)] == 8  # around the wall: 3 up, 2 across, 3 down


def test_a_walled_pocket_is_unreachable():
	ring = {(r, c): STONE for r in range(2, 7) for c in range(2, 7) if r in (2, 6) or c in (2, 6)}
	steps = reachable(make_tiles(ring))
	assert (4, 4) not in steps
	assert (1, 1) in steps


def test_view_edges_and_material_lookup():
	assert in_view(MAP_RADIUS, -MAP_RADIUS)
	assert not in_view(MAP_RADIUS + 1, 0)
	assert material_at(make_tiles({(-1, 2): WATER}), -1, 2) == WATER
