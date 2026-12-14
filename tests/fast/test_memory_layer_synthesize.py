"""Prompt assembly and insight parse tests."""

from pathlib import Path

from memory_layer.synthesize import (
	insight_system_prompt,
	insight_user_prompt,
	parse_insights,
)


def test_parse_insights_strips_citations_and_caps_at_three():
	raw = """
insight: food pressure rising (because 1, 2)
insight: keep distance from npc#9 citing 3
insight: third takeaway
insight: ignored fourth
"""
	parsed = parse_insights(raw)
	assert len(parsed) == 3
	assert "because" not in parsed[0]["text"].lower()
	assert "citing" not in parsed[1]["text"].lower()


def test_prompts_dir_optional_and_guidance_in_user():
	system = insight_system_prompt(prompts_dir=None)
	assert "insight:" in system.lower() or "synthes" in system.lower()
	user = insight_user_prompt(
		observations=["[t1] took damage"],
		guidance=["stay near water"],
		current_tick=12,
	)
	assert "Active guidance" in user
	assert "stay near water" in user
	assert "Current tick: 12" in user


def test_load_prompt_from_dir(tmp_path: Path):
	(tmp_path / "memory_insight_question.txt").write_text("CUSTOM Q", encoding="utf-8")
	system = insight_system_prompt(prompts_dir=tmp_path, include_world_context=False)
	assert system == "CUSTOM Q"


def test_parse_insights_rejects_preamble_only_text():
	parsed = parse_insights("Sure! Here are some thoughts:\n\nNot an insight line.")
	assert parsed == []
	parsed = parse_insights("Sure!\ninsight: real takeaway\n- also fine")
	assert [row["text"] for row in parsed] == ["real takeaway", "also fine"]
