"""Carry out a plan one tick at a time.

Pure: reads only the ``Snapshot``. Each tick the plan is looked up again by its id in
``plans(snapshot)``, so the runner always works from the current view: a creature that
moved is followed, and a plan that is no longer offered (target gone, now unreachable,
nothing left to flee from) is over. Every action returned is an option on the legal menu.
"""

from dataclasses import dataclass

from llm_harness.actions import action_for, fallback, option_id_for
from llm_harness.paths import first_step, step_away
from llm_harness.perception import Option, Snapshot
from llm_harness.plans import FLEE_RADIUS, ONE_TICK, plans

WEAPON_STYLES = {"bow": "range", "wand": "mage"}  # anything else, or bare hands, is melee


@dataclass(frozen=True)
class Step:
	"""One tick of a plan. ``finished`` is True when this action completes it."""

	action: dict[str, dict[str, int]]
	option_id: str | None
	finished: bool = False


def next_step(snapshot: Snapshot, plan_id: str) -> Step | None:
	"""This tick's action for ``plan_id``, or None when the plan is no longer offered."""
	plan = {p.plan_id: p for p in plans(snapshot)}.get(plan_id)
	if plan is None:
		return None
	menu = {option.option_id: option for option in snapshot.options}
	if plan.kind in ONE_TICK:
		return _step(menu.get(plan_id), snapshot, finished=True)
	if plan.kind == "flee":
		threat = next(e for e in snapshot.entities if e.kind == "npc" and e.distance <= FLEE_RADIUS)
		return _step(menu.get(f"move:{step_away(snapshot, threat)}"), snapshot)
	if plan.steps == 0 and plan.kind == "attack":
		return _step(_attack_option(snapshot, plan_id), snapshot)
	if plan.steps == 0:  # standing where gathering happens; nmmo gathers on its own
		return _step(None, snapshot, finished=True)
	return _step(menu.get(f"move:{first_step(snapshot, plan.target)}"), snapshot)


def _attack_option(snapshot: Snapshot, plan_id: str) -> Option | None:
	"""Attack the plan's creature with the equipped weapon's style, else any legal style."""
	entity_id = int(plan_id.split(":")[1])
	npc = next(e for e in snapshot.entities if e.entity_id == entity_id)
	weapon = next(
		(i.name for i in snapshot.inventory if i.equipped and i.name in WEAPON_STYLES), ""
	)
	attacks = [o for o in snapshot.options if o.head == "Attack" and o.args["Target"] == npc.index]
	preferred = f"attack:{npc.index}:{WEAPON_STYLES.get(weapon, 'melee')}"
	return next((o for o in attacks if o.option_id == preferred), attacks[0] if attacks else None)


def _step(option: Option | None, snapshot: Snapshot, finished: bool = False) -> Step:
	"""The option as a Step; Stay (or the menu's fallback) when it is not legal this tick."""
	action = action_for(option) if option else fallback(snapshot.options)
	return Step(action, option_id_for(action, snapshot.options), finished)
