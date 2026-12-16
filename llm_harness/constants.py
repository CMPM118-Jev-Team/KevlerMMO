"""Neural MMO 2.1 facts as plain constants, for code that must not import nmmo.

Pure: no imports. Each value mirrors nmmo's own definition, named in its comment, and
``tests/fast/test_llm_harness_constants.py`` pins them against the installed nmmo so a
version bump that changes one fails the fast gate instead of drifting silently.

Values the harness already defines stay where they are: ``perception.DIRECTIONS``,
``perception.STYLES``, ``perception.MAP_RADIUS`` (the vision radius),
``perception.ITEM_NAMES`` and ``perception.DIRECTION_STEPS``.
"""

# nmmo.lib.material: each material's ``index``
VOID, WATER, GRASS, SCRUB, FOLIAGE, STONE, SLAG, ORE = 0, 1, 2, 3, 4, 5, 6, 7
STUMP, TREE, FRAGMENT, CRYSTAL, WEEDS, HERB, OCEAN, FISH = 8, 9, 10, 11, 12, 13, 14, 15

# nmmo.lib.material.Impassible
IMPASSABLE = frozenset({VOID, WATER, STONE, OCEAN, FISH})

# COMBAT_MELEE_REACH, COMBAT_RANGE_REACH and COMBAT_MAGE_REACH (all equal), Chebyshev distance
ATTACK_REACH = 3

# RESOURCE_DEPLETION_RATE: food and water lost per tick
FOOD_LOSS = 5

# RESOURCE_STARVATION_RATE and RESOURCE_DEHYDRATION_RATE: health lost per tick at 0
STARVE_DAMAGE = 10

# RESOURCE_BASE: food and water start at, and never exceed, this
RESOURCE_MAX = 100

# RESOURCE_HEALTH_REGEN_THRESHOLD * RESOURCE_BASE: health regenerates only while food and
# water are both above this, by RESOURCE_HEALTH_RESTORE_FRACTION of PLAYER_BASE_HEALTH
REGEN_ABOVE = 50
REGEN_PER_TICK = 10

# EXCHANGE_LISTING_DURATION: ticks a listing stays on the market before it is taken down
LISTING_TICKS = 3

# nmmo.entity.npc: the npc_type each NPC class passes to NPC.__init__
NPC_TYPES = {1: "passive", 2: "neutral", 3: "hostile"}


def consumable_restore(level: int) -> int:
	"""PROFESSION_CONSUMABLE_RESTORE: food and water from a ration, or health from a
	potion, of this level."""
	return 50 + 5 * level
