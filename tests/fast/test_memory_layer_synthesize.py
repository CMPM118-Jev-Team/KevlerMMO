"""Tests for insight prompt builders and reply parsing."""

from memory_layer.synthesize import (
	insight_system_prompt,
	insight_user_prompt,
	parse_insights,
)


def test_parse_insights_strips_citations_and_caps_at_three():
	raw = """
insight: Food is scarce north (because of 1, 2)
insight: Flee combat when low HP (1, 3)
- Keep a ration ready
insight: ignored fourth
"""
	parsed = parse_insights(raw)
	assert len(parsed) == 3
	assert parsed[0]["text"] == "Food is scarce north"
	assert parsed[1]["text"] == "Flee combat when low HP"
	assert parsed[2]["text"] == "Keep a ration ready"


def test_user_prompt_numbers_observations():
	text = insight_user_prompt(
		name="agent 1",
		observations=["ate food", "saw npc"],
		prior_insights=["stay near water"],
	)
	assert "Character: agent 1" in text
	assert "1. ate food" in text
	assert "2. saw npc" in text
	assert "stay near water" in text


def test_system_prompt_includes_world_context():
	prompt = insight_system_prompt()
	assert "Neural MMO" in prompt
	assert "insight:" in prompt.lower()
	assert "absolute current vitals" in prompt.lower()
