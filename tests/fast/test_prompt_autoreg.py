"""Tuned plan instructions: same menu and state, only the wording changes."""

from llm_harness_fixtures import make_snapshot

from llm_harness.plans import PLAN_QUESTION, plan_question, plans
from llm_harness.prompts import build
from llm_harness.prompts.autoreg import (
	BASE_INSTRUCTIONS,
	check_instructions,
	extract,
	meta_prompt,
	score,
	tuned_strategy,
)

GOOD = BASE_INSTRUCTIONS + " Drink before `you.water` reaches 30."


def test_tuned_strategy_changes_only_the_instructions():
	snapshot = make_snapshot()
	menu = plans(snapshot)

	tuned = build(snapshot, menu, strategy=tuned_strategy("t", GOOD), trigger="debug")
	base = build(snapshot, menu, trigger="debug")

	assert tuned.state == base.state
	assert tuned.questions[PLAN_QUESTION]["instructions"] == GOOD
	assert tuned.questions[PLAN_QUESTION]["criteria"] == plan_question(menu)["criteria"]


def test_the_current_instructions_pass_the_check():
	assert check_instructions(BASE_INSTRUCTIONS) == []
	assert check_instructions(GOOD) == []
	assert check_instructions(GOOD + " Prefer `flee` or `attack:<id>` over `stay`.") == []


def test_check_rejects_bad_instructions():
	assert check_instructions("  ") == ["the instructions are empty"]
	assert any("length" in e for e in check_instructions("Pick for `you` and `task.text`."))
	assert any("is not a field" in e for e in check_instructions(GOOD + " Use `mana.level`."))
	assert any(
		"must mention `task.text`" in e
		for e in check_instructions(GOOD.replace("`task.text`", "the task"))
	)
	assert any(
		"benchmark task" in e
		for e in check_instructions(GOOD + " Eat 3 food.", banned=["Eat 3 food"])
	)


def test_score_weights_completion_over_progress():
	assert score([]) == 0.0
	assert score([{"agents": 4, "completed": 4, "progress": 1.0}]) == 100.0
	assert score([{"agents": 4, "completed": 0, "progress": 0.5}]) == 15.0


def test_meta_prompt_lists_attempts_lowest_score_first():
	history = [
		{"score": 40.0, "deaths": 1, "calls": 9, "instructions": "high"},
		{"score": 10.0, "deaths": 5, "calls": 9, "instructions": "low"},
	]

	text = meta_prompt(history, "none", "be shorter")

	assert text.index("low") < text.index("high")
	assert "be shorter" in text


def test_extract_takes_the_last_non_empty_block():
	assert extract("<instructions>a</instructions> <instructions> b </instructions>") == "b"
	assert extract("<instructions></instructions>") is None
	assert extract("no tags") is None
