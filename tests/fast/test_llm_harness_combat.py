"""preview_damage against nmmo's own combat.attack, in a small real game.

The game runs on one map generated into a temporary folder (about 2 s), so the test does
not depend on the cached maps in ``maps/``.
"""

import pytest

pytest.importorskip("nmmo")

import nmmo
from nmmo.entity import npc as nmmo_npc
from nmmo.systems import combat
from nmmo.systems import item as nmmo_item

from llm_harness import constants as C
from llm_harness.combat import preview_damage
from llm_harness.env import HarnessConfig
from llm_harness.perception import STYLES


@pytest.fixture(scope="module")
def game(tmp_path_factory):
	config = HarnessConfig(2, 10, path_maps=str(tmp_path_factory.mktemp("maps")) + "/")
	config.set("MAP_FORCE_GENERATION", True)
	config.set("MAP_N", 1)
	env = nmmo.Env(config, seed=1)
	env.reset(seed=1)
	realm = env.realm
	fighter, other = realm.players.values()
	for owner, kind in ((fighter, nmmo_item.Spear), (fighter, nmmo_item.Whetstone)):
		gear = kind(realm, 1)
		owner.inventory.receive(gear)
		gear.use(owner)
	hat = nmmo_item.Hat(realm, 1)
	other.inventory.receive(hat)
	hat.use(other)
	assert fighter.equipment.held.item and fighter.equipment.ammunition.item
	assert other.equipment.hat.item
	fighter.skills.melee.level.update(3)  # level damage
	other.skills.range.exp.update(50)  # a main style, so weaknesses apply
	creature = next(iter(realm.npcs.values()))
	return config, realm, fighter, other, creature


def _health_and_ammo(attacker, target):
	ammo = attacker.equipment.ammunition.item
	return target.resources.health.val, ammo.quantity.val if ammo else None


@pytest.mark.parametrize("progression", [True, False])
def test_preview_matches_a_real_hit_and_changes_nothing(game, monkeypatch, progression):
	config, realm, fighter, other, creature = game
	monkeypatch.setattr(config, "PROGRESSION_SYSTEM_ENABLED", progression)
	pairs = ((fighter, other), (other, fighter), (creature, other), (fighter, creature))
	for style in STYLES:
		for attacker, target in pairs:
			target.resources.health.update(100)
			before = _health_and_ammo(attacker, target)
			expected = preview_damage(config, attacker, target, style)
			assert _health_and_ammo(attacker, target) == before
			dealt = combat.attack(realm, attacker, target, lambda e, s=style: getattr(e.skills, s))
			assert expected == dealt, (style, type(attacker).__name__, type(target).__name__)


def test_npc_types_match_nmmo(game):
	_, realm, fighter, _, _ = game
	classes = (nmmo_npc.Passive, nmmo_npc.PassiveAggressive, nmmo_npc.Aggressive)
	made = {cls(realm, fighter.pos, -100 - i, None).npc_type.val for i, cls in enumerate(classes)}
	assert made == set(C.NPC_TYPES)
	for cls, name in zip(classes, ("passive", "neutral", "hostile"), strict=True):
		assert C.NPC_TYPES[cls(realm, fighter.pos, -200, None).npc_type.val] == name
