"""Direct per-tick control: the model chooses a legal action like an RL policy.

One request per agent per tick, using the question battery in ``questions.py``.
Every tick is therefore logged with the exact state and questions the model saw,
which is the dataset a distillation run needs.
"""

from dataclasses import dataclass, replace

from llm_harness.actions import fallback, option_id_for
from llm_harness.decisions.base import Decision, DecisionRequest
from llm_harness.perception import Snapshot
from llm_harness.questions import ACTION_QUESTION, compose_action
from llm_harness.systemone import Response


@dataclass
class DirectState:
	"""Direct control needs no memory: every tick is its own decision."""


class DirectStrategy:
	"""Select one legal action each tick, with no plan carried between ticks."""

	name = "direct"
	question_kind = "action"

	def new_state(self) -> DirectState:
		"""Start with no memory."""
		return DirectState()

	def request(self, snapshot: Snapshot, state: DirectState, **kwargs) -> DecisionRequest:
		"""Always ask: the model controls the player this tick."""
		return DecisionRequest(self.question_kind, snapshot.options)

	def follow(self, snapshot: Snapshot, state: DirectState, *, source: str = "idle") -> Decision:
		"""Stay when there is nothing to choose or a request could not be made."""
		action = fallback(snapshot.options)
		return Decision(action, source, option_id_for(action, snapshot.options))

	def resolve(
		self,
		snapshot: Snapshot,
		state: DirectState,
		request: DecisionRequest,
		response: Response,
		questions: dict[str, dict],
	) -> Decision:
		"""Compose the typed answers into a legal environment action."""
		view = replace(snapshot, options=tuple(request.menu))
		action = compose_action(response.answers, view)
		return Decision(
			action,
			"model",
			option_id_for(action, view.options),
			confidence=response.confidence(ACTION_QUESTION),
		)
