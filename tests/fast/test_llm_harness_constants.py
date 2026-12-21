"""Pin llm_harness's copies of nmmo facts against the installed nmmo.

Imports nmmo's material, item and config modules only; no environment is built.
"""

import pytest

pytest.importorskip("nmmo")

from nmmo.lib import material
from nmmo.systems import item as nmmo_item

from llm_harness import constants as C
from llm_harness.env import HarnessConfig
from llm_harness.perception import GLYPHS, ITEM_NAMES, MAP_RADIUS
from llm_harness.task_text import ARMS, TOOLS

# nmmo spells foliage "Foilage"
MATERIAL_CLASS = {"FOLIAGE": "Foilage"}
MATERIALS = (
	"VOID",
	"WATER",
	"GRASS",
	"SCRUB",
	"FOLIAGE",
	"STONE",
	"SLAG",
	"ORE",
	"STUMP",
	"TREE",
	"FRAGMENT",
	"CRYSTAL",
	"WEEDS",
	"HERB",
	"OCEAN",
	"FISH",
)


@pytest.fixture(scope="module")
def config():
	return HarnessConfig(1, 10)


def test_material_ids_match_nmmo():
	for name in MATERIALS:
		cls = getattr(material, MATERIAL_CLASS.get(name, name.capitalize()))
		assert getattr(C, name) == cls.index, name


def test_impassable_matches_nmmo():
	assert {m.index for m in material.Impassible} == C.IMPASSABLE


def test_glyphs_cover_every_material():
	assert set(GLYPHS) == {m.index for m in material.All}
	assert len(set(GLYPHS.values())) == len(GLYPHS)


def test_item_names_match_nmmo():
	for type_id, name in ITEM_NAMES.items():
		assert type_id == getattr(nmmo_item, name.capitalize()).ITEM_TYPE_ID, name


def test_reach_and_vision_match_the_harness_config(config):
	reaches = {config.COMBAT_MELEE_REACH, config.COMBAT_RANGE_REACH, config.COMBAT_MAGE_REACH}
	assert reaches == {C.ATTACK_REACH}
	assert config.PLAYER_VISION_RADIUS == MAP_RADIUS


def test_listings_last_as_long_as_in_the_harness_config(config):
	assert config.EXCHANGE_LISTING_DURATION == C.LISTING_TICKS


def test_buy_executes_before_sell_in_nmmo():
	from nmmo.core.action import Buy, Sell

	assert Buy.priority < Sell.priority


def test_hunger_matches_the_harness_config(config):
	assert config.RESOURCE_DEPLETION_RATE == C.FOOD_LOSS
	assert config.RESOURCE_STARVATION_RATE == C.STARVE_DAMAGE
	assert config.RESOURCE_DEHYDRATION_RATE == C.STARVE_DAMAGE
	assert config.RESOURCE_BASE == C.RESOURCE_MAX
	assert config.RESOURCE_HEALTH_REGEN_THRESHOLD * config.RESOURCE_BASE == C.REGEN_ABOVE
	assert config.RESOURCE_HEALTH_RESTORE_FRACTION * config.PLAYER_BASE_HEALTH == C.REGEN_PER_TICK


def test_consumable_restore_matches_the_harness_config(config):
	for level in range(11):
		assert C.consumable_restore(level) == config.PROFESSION_CONSUMABLE_RESTORE(level)


def test_task_text_arms_and_tools_match_nmmo():
	from nmmo.systems import skill as nmmo_skill

	from curriculum_generation.manual_curriculum import TOOL_FOR_SKILL

	arms = {
		style.__name__.lower(): (weapon.__name__.lower(), ammo.__name__.lower())
		for style, weapon, ammo in zip(
			nmmo_skill.COMBAT_SKILL, nmmo_item.WEAPON, nmmo_item.AMMUNITION, strict=True
		)
	}
	tools = {
		skill.__name__.lower(): tool.__name__.lower() for skill, tool in TOOL_FOR_SKILL.items()
	}
	assert arms == ARMS
	assert tools == TOOLS
