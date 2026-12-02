"""Composable prompt strategies.

A strategy is data: a state renderer, a question builder and an ordered tuple of
enrichers. ``build_variants`` produces two or more prompts from the same
``Snapshot``, which is the seam future ASCII/compressed strategies and context
distillation will use. This module is pure: no nmmo, model or network imports.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from llm_harness.perception import Snapshot
from llm_harness.plans import Plan
from llm_harness.prompts.context import PromptContext
from llm_harness.prompts.questions import PlanQuestionBuilder, QuestionBuilder
from llm_harness.prompts.renderers import JsonStateRenderer, StateRenderer
from llm_harness.prompts.sections import facts_from_snapshot
from llm_harness.prompts.token_budget import estimate_tokens


@dataclass(frozen=True)
class PromptBundle:
	"""The exact state and questions sent for one decision, with its strategy name."""

	name: str
	state: dict
	questions: dict[str, dict]
	token_estimate: int | None = None


class ContextEnricher(Protocol):
	"""Adds facts to a context; teammates implement this for memory/personality."""

	def enrich(self, context: PromptContext, snapshot: Snapshot) -> None:
		"""Mutate ``context`` using only plain data from ``snapshot``."""
		...


@dataclass(frozen=True)
class PromptStrategy:
	"""One named way of turning a snapshot and a plan menu into a prompt."""

	name: str
	state_renderer: StateRenderer
	question_builder: QuestionBuilder
	enrichers: tuple[ContextEnricher, ...] = ()

	def build(
		self,
		snapshot: Snapshot,
		menu: tuple[Plan, ...],
		*,
		entity_limit: int = 20,
		trigger: str | None = None,
		current_plan_desc: str | None = None,
	) -> PromptBundle:
		"""Build the request for one decision point."""
		context = facts_from_snapshot(snapshot, entity_limit=entity_limit)
		for enricher in self.enrichers:
			enricher.enrich(context, snapshot)
		state = self.state_renderer.render(context)
		if trigger is not None:
			state["plan"] = {"asked_because": trigger, "current": current_plan_desc}
		questions = self.question_builder.build(menu, context)
		return PromptBundle(self.name, state, questions, estimate_tokens(state, questions))


_STRATEGIES: dict[str, PromptStrategy] = {}


def register(strategy: PromptStrategy) -> PromptStrategy:
	"""Register a strategy by name; returns it so it can be used as a decorator."""
	_STRATEGIES[strategy.name] = strategy
	return strategy


def get(name: str | PromptStrategy) -> PromptStrategy:
	"""Resolve a strategy name or return a strategy object unchanged."""
	if isinstance(name, PromptStrategy):
		return name
	if name not in _STRATEGIES:
		raise KeyError(f"unknown prompt strategy {name!r}; known: {sorted(_STRATEGIES)}")
	return _STRATEGIES[name]


def build(
	snapshot: Snapshot,
	menu: tuple[Plan, ...],
	*,
	strategy: str | PromptStrategy = "full-json",
	entity_limit: int = 20,
	trigger: str | None = None,
	current_plan_desc: str | None = None,
) -> PromptBundle:
	"""Build one prompt with the named strategy."""
	return get(strategy).build(
		snapshot,
		menu,
		entity_limit=entity_limit,
		trigger=trigger,
		current_plan_desc=current_plan_desc,
	)


def build_variants(
	snapshot: Snapshot,
	menu: tuple[Plan, ...],
	names: Sequence[str | PromptStrategy],
	**kwargs,
) -> dict[str, PromptBundle]:
	"""Build several views of the same decision point, keyed by strategy name."""
	out = {}
	for name in names:
		bundle = build(snapshot, menu, strategy=name, **kwargs)
		out[bundle.name] = bundle
	return out


register(PromptStrategy("full-json", JsonStateRenderer(), PlanQuestionBuilder()))
