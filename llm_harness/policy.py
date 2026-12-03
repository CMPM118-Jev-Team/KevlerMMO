"""One policy: pick a decision strategy, then let it decide each tick.

The policy is a thin coordinator. A decision strategy says what to ask and how
to turn an answer into an action; a prompt strategy says how the state and
questions are presented. The default ``plan`` strategy asks for a multi-tick
plan only when needed, while ``direct`` asks for a legal action every tick.
"""

from collections.abc import Callable

from llm_harness.decisions import (
	DAMAGE_COOLDOWN,
	INTERVAL,
	Decision,
	DecisionStrategy,
)
from llm_harness.decisions import (
	get as get_decision_strategy,
)
from llm_harness.perception import Snapshot
from llm_harness.prompts import PromptStrategy
from llm_harness.prompts import get as get_prompt_strategy
from llm_harness.prompts.strategies import build as build_prompt
from llm_harness.systemone import SystemOneClient

__all__ = ["DAMAGE_COOLDOWN", "INTERVAL", "Decision", "SystemOnePolicy"]


class SystemOnePolicy:
	"""Coordinate decision state, prompt building and one model client."""

	def __init__(
		self,
		client: SystemOneClient | None = None,
		*,
		entity_limit: int = 20,
		interval: int = INTERVAL,
		prompt_strategy: str | PromptStrategy = "full-json",
		decision_strategy: str | DecisionStrategy = "plan",
		observe: Callable[[Snapshot], None] | None = None,
		enrich_state: Callable[[dict], dict] | None = None,
	) -> None:
		self.client = client
		self.entity_limit = entity_limit
		self.interval = interval
		self.prompt_strategy = prompt_strategy
		self.decision_strategy = decision_strategy
		self.observe = observe
		self.enrich_state = enrich_state
		self.decision = get_decision_strategy(decision_strategy)
		prompt = get_prompt_strategy(prompt_strategy)
		kind = self.decision.question_kind
		if kind not in prompt.question_builders:
			raise ValueError(
				f"prompt strategy {prompt.name!r} has no question builder for {kind!r}; "
				f"supported: {sorted(prompt.question_builders)}"
			)
		self.states: dict[int, object] = {}

	def act(self, snapshot: Snapshot) -> Decision:
		"""Decide one tick for one agent."""
		if self.observe is not None:
			self.observe(snapshot)
		state = self.states.setdefault(snapshot.agent_id, self.decision.new_state())
		request = self.decision.request(
			snapshot, state, interval=self.interval, damage_cooldown=DAMAGE_COOLDOWN
		)
		if request is None:
			decision = self.decision.follow(snapshot, state)
		elif not request.menu:
			# Nothing to choose: stay, and look again next tick at no cost.
			decision = self.decision.follow(snapshot, state, source="idle")
			decision.trigger = request.trigger
		else:
			decision = self._ask(snapshot, state, request)
		decision.decision_strategy = self.decision.name
		return decision

	def _ask(self, snapshot: Snapshot, state: object, request) -> Decision:
		"""Build the prompt, ask the model once, and resolve its answer."""
		bundle = build_prompt(
			snapshot,
			request.menu,
			strategy=self.prompt_strategy,
			kind=request.kind,
			entity_limit=self.entity_limit,
			trigger=request.trigger,
			current_plan_desc=request.current_plan_desc,
		)
		if self.client is None:
			raise RuntimeError(
				"SystemOnePolicy needs a client when the decision strategy requests a model call"
			)
		prompt_state = bundle.state
		if self.enrich_state is not None:
			prompt_state = self.enrich_state(prompt_state)
		response = self.client.system_one(prompt_state, bundle.questions)
		decision = self.decision.resolve(snapshot, state, request, response, bundle.questions)
		decision.trigger = request.trigger
		decision.response = response
		decision.state = prompt_state
		decision.questions = bundle.questions
		decision.bundle = bundle
		return decision
