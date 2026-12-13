"""Pure snapshot/state diffing into concise, timestamped observation sentences."""

from __future__ import annotations

from typing import Any

# Vitals that cross these values emit a threshold observation.
_VITAL_THRESHOLDS = (75, 50, 25, 10)


def observations_from_snapshot(previous: Any | None, current: Any) -> list[str]:
	"""Diff two Snapshot-like objects into short observation lines.

	Tracks entities by stable ``entity_id`` (not relative grid coords) so movement
	does not spam "entered view". Prefers Snapshot attributes; falls back to
	``to_state``-shaped dicts for tests.
	"""
	curr = _view(current)
	tick = curr["tick"]
	prefix = f"[t{tick}] "

	if previous is None:
		you = curr["you"]
		task = curr["task"]
		return [
			prefix
			+ f"agent {you.get('agent_id')} starts "
			+ f"hp={you.get('health')} food={you.get('food')} water={you.get('water')} "
			+ f"task={task.get('text')!r}"
		]

	prev = _view(previous)
	lines: list[str] = []
	lines.extend(_vital_lines(prefix, prev["you"], curr["you"]))
	lines.extend(_task_lines(prefix, prev["task"], curr["task"]))
	lines.extend(_entity_lines(prefix, prev["entities"], curr["entities"]))
	lines.extend(_inventory_lines(prefix, prev["inventory"], curr["inventory"]))
	history = curr["history"]
	prev_history = prev["history"]
	if history and history != prev_history:
		lines.append(prefix + f"last action: {history[-1]}")
	return lines


def _vital_lines(prefix: str, prev_you: dict, you: dict) -> list[str]:
	lines: list[str] = []
	for key in ("health", "food", "water"):
		before, after = prev_you.get(key), you.get(key)
		if before is None or after is None or before == after:
			continue
		try:
			b_i, a_i = int(before), int(after)
		except (TypeError, ValueError):
			lines.append(prefix + f"{key} {before} -> {after}")
			continue
		delta = a_i - b_i
		if key == "health" and delta < 0:
			lines.append(prefix + f"took {-delta} damage (hp {b_i}->{a_i})")
		elif abs(delta) >= 5:
			lines.append(prefix + f"{key} {b_i}->{a_i}")
		# At most one threshold line: lowest crossed on drop, highest on recover.
		if delta < 0:
			crossed = [t for t in _VITAL_THRESHOLDS if b_i > t >= a_i]
			if crossed:
				threshold = min(crossed)
				lines.append(prefix + f"{key} dropped to {threshold} or below")
		elif delta > 0:
			crossed = [t for t in _VITAL_THRESHOLDS if b_i < t <= a_i]
			if crossed:
				threshold = max(crossed)
				lines.append(prefix + f"{key} recovered above {threshold}")
	if prev_you.get("gold") != you.get("gold"):
		lines.append(prefix + f"gold {prev_you.get('gold')} -> {you.get('gold')}")
	return lines


def _task_lines(prefix: str, prev_task: dict, task: dict) -> list[str]:
	lines: list[str] = []
	if prev_task.get("progress") != task.get("progress"):
		lines.append(
			prefix
			+ f"task progress {prev_task.get('progress')} -> {task.get('progress')} "
			+ f"({task.get('text')})"
		)
	if task.get("complete") and not prev_task.get("complete"):
		lines.append(prefix + f"task completed: {task.get('text')}")
	return lines


def _entity_lines(prefix: str, prev_entities: list, curr_entities: list) -> list[str]:
	lines: list[str] = []
	prev_ents = _entity_map(prev_entities)
	curr_ents = _entity_map(curr_entities)
	for eid, row in curr_ents.items():
		kind = row.get("kind") or "entity"
		if eid not in prev_ents:
			dr, dc = row.get("dr"), row.get("dc")
			where = ""
			if dr is not None and dc is not None:
				where = f" at ({int(dr):+d},{int(dc):+d})"
			lines.append(prefix + f"{kind}#{eid} appeared{where} hp={row.get('health')}")
			continue
		old = prev_ents[eid]
		oh, nh = old.get("health"), row.get("health")
		if oh is not None and nh is not None and oh != nh:
			try:
				if int(nh) < int(oh):
					lines.append(prefix + f"{kind}#{eid} hp {oh}->{nh}")
			except (TypeError, ValueError):
				pass
		dmg_in = row.get("dmg_in")
		if dmg_in and dmg_in != old.get("dmg_in"):
			lines.append(prefix + f"{kind}#{eid} dealt/took hit dmg_in={dmg_in}")
	for eid, row in prev_ents.items():
		if eid not in curr_ents:
			lines.append(prefix + f"{row.get('kind') or 'entity'}#{eid} left view or died")
	return lines


def _inventory_lines(prefix: str, prev_inv_rows: list, curr_inv_rows: list) -> list[str]:
	lines: list[str] = []
	prev_inv = {(row.get("slot"), row.get("item")) for row in prev_inv_rows}
	curr_inv = {(row.get("slot"), row.get("item")) for row in curr_inv_rows}
	for slot, item in curr_inv - prev_inv:
		if item:
			lines.append(prefix + f"gained {item} in slot {slot}")
	for slot, item in prev_inv - curr_inv:
		if item:
			lines.append(prefix + f"used or lost {item} from slot {slot}")
	return lines


def _view(obj: Any) -> dict[str, Any]:
	"""Normalize Snapshot or state-dict into a common mapping."""
	if isinstance(obj, dict):
		you = dict(obj.get("you") or {})
		task = dict(obj.get("task") or {})
		return {
			"tick": obj.get("tick", 0),
			"you": you,
			"task": task,
			"entities": list(obj.get("entities") or []),
			"inventory": list(obj.get("inventory") or []),
			"history": list(obj.get("history") or []),
		}
	entities = []
	for ent in getattr(obj, "entities", ()) or ():
		entities.append(
			{
				"entity_id": getattr(ent, "entity_id", None),
				"kind": getattr(ent, "kind", None),
				"dr": getattr(ent, "dr", None),
				"dc": getattr(ent, "dc", None),
				"health": getattr(ent, "health", None),
				"dmg_in": getattr(ent, "dmg_in", 0),
			}
		)
	inventory = []
	for item in getattr(obj, "inventory", ()) or ():
		name = getattr(item, "name", None) or getattr(item, "item", None)
		inventory.append({"slot": getattr(item, "slot", None), "item": name})
	return {
		"tick": getattr(obj, "tick", 0),
		"you": {
			"agent_id": getattr(obj, "agent_id", None),
			"health": getattr(obj, "health", None),
			"food": getattr(obj, "food", None),
			"water": getattr(obj, "water", None),
			"gold": getattr(obj, "gold", None),
		},
		"task": {
			"text": getattr(obj, "task_text", "") or "",
			"progress": getattr(obj, "task_progress", 0.0),
			"complete": getattr(obj, "task_completed", False),
		},
		"entities": entities,
		"inventory": inventory,
		"history": list(getattr(obj, "history", ()) or ()),
	}


def _entity_map(entities: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
	"""Index entities by stable id; skip self and rows without an id."""
	out: dict[int, dict[str, Any]] = {}
	for row in entities:
		if row.get("kind") == "you":
			continue
		eid = row.get("entity_id")
		if eid is None:
			# State-dict fallback: target index is unstable across moves — skip
			# appear/disappear spam when no stable id is available.
			continue
		try:
			out[int(eid)] = row
		except (TypeError, ValueError):
			continue
	return out
