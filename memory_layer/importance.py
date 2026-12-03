"""Build and apply Jev score questions for new insights."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from memory_layer.synthesize import load_prompt

DEFAULT_IMPORTANCE = 4.0
IMPORTANCE_MAX = 9.0


def importance_levels() -> list[str]:
	"""Load 0-9 level lines from ``prompts/memory_insight_importance_levels.txt``."""
	raw = load_prompt("memory_insight_importance_levels.txt")
	levels = [line.strip() for line in raw.splitlines() if line.strip()]
	return levels or [
		"noise",
		"barely related",
		"weak background",
		"mild context",
		"situationally useful",
		"clearly useful",
		"important",
		"high stakes",
		"urgent",
		"critical",
	]


def build_importance_questions(
	insights: Sequence[str],
	*,
	name: str = "agent",
) -> dict[str, dict]:
	"""Build one System One ``score`` question per insight text.

	Args:
		insights: New insight lines to score (order preserved).
		name: Agent label interpolated into the question template.

	Returns:
		Mapping ``insight_importance_<i>`` → score question dict.
	"""
	template = load_prompt(
		"memory_insight_importance_question.txt",
		"Given {{name}}'s current state, how important is this insight? Insight: {{insight}}",
	)
	levels = importance_levels()
	criteria = {str(i): levels[i] if i < len(levels) else f"level {i}" for i in range(10)}
	questions: dict[str, dict] = {}
	for i, text in enumerate(insights):
		instructions = template.replace("{{name}}", name).replace("{{insight}}", text.strip())
		questions[f"insight_importance_{i}"] = {
			"type": "score",
			"instructions": instructions,
			"criteria": criteria,
		}
	return questions


def apply_importance_scores(
	answers: Mapping[str, Mapping],
	count: int,
	*,
	default: float = DEFAULT_IMPORTANCE,
) -> list[float]:
	"""Read score answers into a list aligned with insight indices.

	Missing or invalid answers become ``default`` (SurvivalGame uses 4).
	"""
	scores: list[float] = []
	for i in range(count):
		answer = answers.get(f"insight_importance_{i}") or {}
		value = answer.get("score")
		if isinstance(value, bool) or not isinstance(value, (int, float)):
			scores.append(default)
			continue
		scores.append(max(0.0, min(IMPORTANCE_MAX, float(value))))
	return scores
