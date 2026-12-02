"""Tests for insight importance question helpers."""

from memory_layer.importance import apply_importance_scores, build_importance_questions


def test_build_importance_questions_are_scores():
	questions = build_importance_questions(["keep eating", "avoid combat"], name="Ada")
	assert set(questions) == {"insight_importance_0", "insight_importance_1"}
	for question in questions.values():
		assert question["type"] == "score"
		assert len(question["criteria"]) == 10
		assert "Ada" in question["instructions"]


def test_apply_importance_scores_defaults_missing():
	scores = apply_importance_scores(
		{"insight_importance_0": {"score": 8.0}},
		count=2,
		default=4.0,
	)
	assert scores == [8.0, 4.0]
