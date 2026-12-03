"""Pure helpers that turn state/snapshot-like dicts into observation sentences."""

from __future__ import annotations

from typing import Any


def observations_from_states(
	previous: dict[str, Any] | None,
	current: dict[str, Any],
) -> list[str]:
	"""Diff two ``to_state``-shaped dicts into short observation lines.

	Args:
		previous: Prior tick state for this agent, or ``None`` on the first tick.
		current: Current tick state.

	Returns:
		Human-readable event sentences for ``MemoryStore.add_observation``.
	"""
	lines: list[str] = []
	you = current.get("you") or {}
	task = current.get("task") or {}
	tick = current.get("tick")

	if previous is None:
		lines.append(
			f"tick {tick}: agent {you.get('agent_id')} starts "
			f"hp={you.get('health')} food={you.get('food')} water={you.get('water')} "
			f"task={task.get('text')!r}"
		)
		return lines

	prev_you = previous.get("you") or {}
	status_parts: list[str] = []
	for key in ("health", "food", "water", "gold"):
		before, after = prev_you.get(key), you.get(key)
		if before != after:
			status_parts.append(f"{key} {before} -> {after}")
	if status_parts:
		lines.append("your " + ", ".join(status_parts))

	prev_task = previous.get("task") or {}
	if prev_task.get("progress") != task.get("progress"):
		lines.append(
			f"task progress {prev_task.get('progress')} -> {task.get('progress')} "
			f"({task.get('text')})"
		)
	if task.get("complete") and not prev_task.get("complete"):
		lines.append(f"task completed: {task.get('text')}")

	prev_ids = {
		(row.get("kind"), row.get("dr"), row.get("dc"))
		for row in previous.get("entities") or []
		if row.get("kind") != "you"
	}
	curr_entities = [row for row in current.get("entities") or [] if row.get("kind") != "you"]
	for row in curr_entities:
		key = (row.get("kind"), row.get("dr"), row.get("dc"))
		if key not in prev_ids:
			lines.append(
				f"{row.get('kind')} entered view at ({row.get('dr'):+d},{row.get('dc'):+d}) "
				f"hp={row.get('health')}"
			)

	prev_inv = {(row.get("slot"), row.get("item")) for row in previous.get("inventory") or []}
	for row in current.get("inventory") or []:
		key = (row.get("slot"), row.get("item"))
		if key not in prev_inv:
			lines.append(f"gained {row.get('item')} in slot {row.get('slot')}")

	legal = current.get("legal") or {}
	if "attack_targets" in legal and "attack_targets" not in (previous.get("legal") or {}):
		lines.append(f"attack became legal vs targets {legal.get('attack_targets')}")

	history = current.get("history") or []
	prev_history = previous.get("history") or []
	if history and history != prev_history:
		lines.append(f"last action: {history[-1]}")

	return lines
