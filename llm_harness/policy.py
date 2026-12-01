"""One policy: deterministic life support first, then the decision model.

Jev is an evaluator, not an agent. It has no memory of the previous tick and no
world model, so the cheapest way to keep an agent alive is code: eat before
starving, drink a potion before dying. Those rules are deterministic, free
and instant, and they are the "use code when you can" half of the TypeSafe
architecture. Fleeing is a choice rather than a rule: plans.py offers it as
the "flee" plan.

The model is asked only when the rules have nothing to say, which is most of
the interesting ticks: where to go, what to attack, what to trade.
"""

from dataclasses import dataclass, field

from llm_harness.actions import fallback, option_id_for
from llm_harness.perception import POTION, RATION, Snapshot, to_state, usable_items
from llm_harness.questions import ACTION_QUESTION, build_questions, compose_action
from llm_harness.systemone import Response, SystemOneClient

DEFAULT_FOOD_THRESHOLD = 25
DEFAULT_WATER_THRESHOLD = 25
DEFAULT_POTION_THRESHOLD = 40


@dataclass
class Decision:
	"""One tick's action, with enough context to log and explain it."""

	action: dict[str, dict[str, int]]
	source: str
	option_id: str | None = None
	confidence: float | None = None
	response: Response | None = None
	state: dict = field(default_factory=dict)
	questions: dict = field(default_factory=dict)
	error: str | None = None


def survival_action(
	snapshot: Snapshot,
	*,
	food_threshold: int = DEFAULT_FOOD_THRESHOLD,
	water_threshold: int = DEFAULT_WATER_THRESHOLD,
	potion_threshold: int = DEFAULT_POTION_THRESHOLD,
) -> dict[str, dict[str, int]] | None:
	"""Eat or drink when a threshold is crossed, else ``None``.

	A ration restores both food and water; a potion restores health. Both only
	appear in ``Use`` when the level and listing rules allow it, so the rules
	never propose an action the environment would drop.
	"""
	by_name = {item.name: item for item in usable_items(snapshot)}

	if snapshot.food < food_threshold or snapshot.water < water_threshold:
		ration = by_name.get(RATION)
		if ration is not None:
			return {"Use": {"InventoryItem": ration.slot}}

	if snapshot.health < potion_threshold:
		potion = by_name.get(POTION)
		if potion is not None:
			return {"Use": {"InventoryItem": potion.slot}}

	return None


class SystemOnePolicy:
	"""Rules, then one System One request, then composition."""

	def __init__(
		self,
		client: SystemOneClient | None = None,
		*,
		use_rules: bool = True,
		entity_limit: int = 20,
		**thresholds: int,
	) -> None:
		self.client = client
		self.use_rules = use_rules
		self.entity_limit = entity_limit
		self.thresholds = thresholds

	def act(self, snapshot: Snapshot) -> Decision:
		"""Decide one tick for one agent."""
		if self.use_rules:
			action = survival_action(snapshot, **self.thresholds)
			if action is not None:
				return Decision(
					action=action,
					source="rules",
					option_id=option_id_for(action, snapshot.options),
				)

		state = to_state(snapshot, entity_limit=self.entity_limit)
		questions = build_questions(snapshot)
		if not questions:
			return Decision(
				action=fallback(snapshot.options),
				source="idle",
				option_id=option_id_for(fallback(snapshot.options), snapshot.options),
				state=state,
			)

		if self.client is None:
			raise RuntimeError(
				"SystemOnePolicy needs a client unless every tick is handled by rules"
			)

		response = self.client.system_one(state, questions)
		action = compose_action(response.answers, snapshot)
		return Decision(
			action=action,
			source="model",
			option_id=option_id_for(action, snapshot.options),
			confidence=response.confidence(ACTION_QUESTION),
			response=response,
			state=state,
			questions=questions,
		)
