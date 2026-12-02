"""One policy: every tick goes to the decision model.

Jev is an evaluator, not an agent. It has no memory of the previous tick and no
world model, so each tick it answers questions built from the legal menu. There
are no automatic survival rules: eating a ration, drinking a potion and fleeing
are choices like any other, through the use-item and move questions (and the
"flee" plan in plans.py). Code only steps in when there is nothing to decide.
"""

from dataclasses import dataclass, field

from llm_harness.actions import fallback, option_id_for
from llm_harness.perception import Snapshot, to_state
from llm_harness.questions import ACTION_QUESTION, build_questions, compose_action
from llm_harness.systemone import Response, SystemOneClient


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


class SystemOnePolicy:
	"""One System One request per tick, then composition."""

	def __init__(
		self,
		client: SystemOneClient | None = None,
		*,
		entity_limit: int = 20,
	) -> None:
		self.client = client
		self.entity_limit = entity_limit

	def act(self, snapshot: Snapshot) -> Decision:
		"""Decide one tick for one agent."""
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
			raise RuntimeError("SystemOnePolicy needs a client when there are questions to ask")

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
