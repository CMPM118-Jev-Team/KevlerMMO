"""Ways of building the typed questions for one agent-tick."""

from typing import Protocol

from llm_harness.plans import PLAN_QUESTION, Plan, plan_question
from llm_harness.prompts.context import PromptContext


class QuestionBuilder(Protocol):
	"""Build the question map for one plan menu."""

	def build(self, menu: tuple[Plan, ...], context: PromptContext) -> dict[str, dict]:
		"""Return named System One questions."""
		...


class PlanQuestionBuilder:
	"""The current plan-choice question, with the full plan descriptions."""

	def build(self, menu: tuple[Plan, ...], context: PromptContext) -> dict[str, dict]:
		"""Return the single plan question for ``menu``."""
		return {PLAN_QUESTION: plan_question(menu)}
