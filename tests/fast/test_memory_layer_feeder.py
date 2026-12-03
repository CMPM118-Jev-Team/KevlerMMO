"""Tests for NMMO state → observation feeder."""

from memory_layer.feeder import observations_from_states


def test_first_tick_emits_start_line():
	current = {
		"tick": 1,
		"you": {"agent_id": 2, "health": 100, "food": 100, "water": 100, "gold": 0},
		"task": {"text": "Eat 3 food.", "progress": 0.0, "complete": False},
		"entities": [],
		"inventory": [],
		"legal": {},
	}
	lines = observations_from_states(None, current)
	assert len(lines) == 1
	assert "agent 2 starts" in lines[0]


def test_diff_emits_vital_and_entity_lines():
	prev = {
		"tick": 1,
		"you": {"agent_id": 1, "health": 100, "food": 50, "water": 50, "gold": 1},
		"task": {"text": "Eat 3 food.", "progress": 0.0, "complete": False},
		"entities": [{"kind": "you", "dr": 0, "dc": 0, "health": 100}],
		"inventory": [],
		"legal": {"move": ["north"]},
		"history": [],
	}
	curr = {
		"tick": 2,
		"you": {"agent_id": 1, "health": 100, "food": 40, "water": 50, "gold": 1},
		"task": {"text": "Eat 3 food.", "progress": 0.0, "complete": False},
		"entities": [
			{"kind": "you", "dr": 0, "dc": 0, "health": 100},
			{"kind": "npc", "dr": 1, "dc": 0, "health": 80},
		],
		"inventory": [{"slot": 0, "item": "ration"}],
		"legal": {"move": ["north"]},
		"history": ["move:north"],
	}
	lines = observations_from_states(prev, curr)
	status = [line for line in lines if line.startswith("your ")]
	assert status == ["your food 50 -> 40"]
	assert any("npc entered view" in line for line in lines)
	assert any("gained ration" in line for line in lines)
	assert any("last action: move:north" in line for line in lines)


def test_same_tick_status_changes_merge_into_one_line():
	prev = {
		"tick": 1,
		"you": {"agent_id": 1, "health": 100, "food": 50, "water": 50, "gold": 1},
		"task": {"text": "Eat 3 food.", "progress": 0.0, "complete": False},
		"entities": [],
		"inventory": [],
		"legal": {},
		"history": [],
	}
	curr = {
		"tick": 2,
		"you": {"agent_id": 1, "health": 90, "food": 40, "water": 45, "gold": 1},
		"task": {"text": "Eat 3 food.", "progress": 0.0, "complete": False},
		"entities": [],
		"inventory": [],
		"legal": {},
		"history": [],
	}
	lines = observations_from_states(prev, curr)
	status = [line for line in lines if line.startswith("your ")]
	assert status == ["your health 100 -> 90, food 50 -> 40, water 50 -> 45"]
