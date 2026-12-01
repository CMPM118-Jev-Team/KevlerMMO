"""Preview one hit's damage without dealing it.

``nmmo.systems.combat.attack`` works out the damage and applies it in one call: it takes
the target's health, fires the attacker's ammunition and logs the hit. ``preview_damage``
repeats the same arithmetic step for step and changes nothing, so a decision layer can say
what a fight would cost before choosing it. ``tests/fast/test_llm_harness_combat.py``
checks it against ``attack`` itself.

With ``env`` and ``adapter``, one of the modules in ``llm_harness`` that import nmmo.
"""

from nmmo.systems import combat

# style -> (base damage without progression, base with progression, extra per skill level)
_DAMAGE = {
	"melee": (
		"COMBAT_MELEE_DAMAGE",
		"PROGRESSION_MELEE_BASE_DAMAGE",
		"PROGRESSION_MELEE_LEVEL_DAMAGE",
	),
	"range": (
		"COMBAT_RANGE_DAMAGE",
		"PROGRESSION_RANGE_BASE_DAMAGE",
		"PROGRESSION_RANGE_LEVEL_DAMAGE",
	),
	"mage": (
		"COMBAT_MAGE_DAMAGE",
		"PROGRESSION_MAGE_BASE_DAMAGE",
		"PROGRESSION_MAGE_LEVEL_DAMAGE",
	),
}


def preview_damage(config, attacker, target, style: str) -> int:
	"""Damage one ``style`` hit from ``attacker`` would deal ``target`` right now.

	``style`` is one of ``perception.STYLES``. Follows ``combat.attack`` in nmmo 2.1 but
	applies no damage, fires no ammunition and logs no event.
	"""
	plain, base, per_level = _DAMAGE[style]
	skill = getattr(attacker.skills, style)

	offense = getattr(config, plain)
	level_damage = 0
	if config.PROGRESSION_SYSTEM_ENABLED:
		offense = getattr(config, base)
		level_damage = getattr(config, per_level)
	if attacker.is_player:
		offense += level_damage * skill.level.val
	if attacker.is_npc and config.EQUIPMENT_SYSTEM_ENABLED:
		offense = 0  # NPCs fight with their equipment only

	defense = 0
	if config.PROGRESSION_SYSTEM_ENABLED and target.is_player:
		defense = config.PROGRESSION_BASE_DEFENSE + config.PROGRESSION_LEVEL_DEFENSE * (
			combat.level(target.skills)
		)

	if config.EQUIPMENT_SYSTEM_ENABLED:
		offense += attacker.equipment.total(lambda e: getattr(e, f"{style}_attack"))
		defense += target.equipment.total(lambda e: getattr(e, f"{style}_defense"))

	multiplier = combat.damage_multiplier(config, skill, target)
	damage = config.COMBAT_DAMAGE_FORMULA(
		offense, defense, multiplier, config.COMBAT_MINIMUM_DAMAGE_PROPORTION
	)
	return max(int(damage), 0)
