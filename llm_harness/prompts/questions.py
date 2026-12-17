"""Ways of building the typed questions for one agent-tick.

A prompt strategy owns presentation, so it holds one builder per decision
question kind. ``plan`` is the existing multi-tick choice; ``action`` is the
per-tick legal-action battery in ``llm_harness.questions``, used by direct
control. Adding a compressed wording means adding builders here, without
touching a decision strategy.
"""

from dataclasses import replace
from typing import Protocol

from llm_harness.perception import Snapshot
from llm_harness.plans import Plan, plan_questions
from llm_harness.prompts.context import PromptContext
from llm_harness.questions import build_questions


class QuestionBuilder(Protocol):
	"""Build the question map for one menu and question kind."""

	def build(
		self, menu: tuple, context: PromptContext, snapshot: Snapshot | None = None
	) -> dict[str, dict]:
		"""Return named System One questions."""
		...


class PlanQuestionBuilder:
	"""The plan-choice question with the full plan descriptions, plus trade follow-ups."""

	def build(
		self, menu: tuple[Plan, ...], context: PromptContext, snapshot: Snapshot | None = None
	) -> dict[str, dict]:
		"""Return the plan question for ``menu`` and its trade follow-up questions."""
		return plan_questions(menu)


class ActionQuestionBuilder:
	"""The per-tick action battery over a legal-option menu."""

	def build(
		self, menu: tuple, context: PromptContext, snapshot: Snapshot | None = None
	) -> dict[str, dict]:
		"""Return the action questions for ``menu``, using the current snapshot."""
		if snapshot is None:
			raise ValueError("ActionQuestionBuilder needs the snapshot")
		return build_questions(replace(snapshot, options=tuple(menu)))
