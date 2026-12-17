"""The current multi-tick plan strategy, moved out of the policy unchanged.

The model picks a plan; this strategy re-looks it up in every new snapshot and
carries out one step per tick. It asks again only when the plan is gone, the
agent took damage, or it has followed the plan for ``interval`` ticks.
"""

from dataclasses import dataclass

from llm_harness.actions import fallback, option_id_for
from llm_harness.decisions.base import (
	DAMAGE_COOLDOWN,
	INTERVAL,
	Decision,
	DecisionRequest,
)
from llm_harness.perception import Snapshot
from llm_harness.plans import PLAN_QUESTION, WAIT, plans, resolve_plan
from llm_harness.runner import Step, next_step
from llm_harness.systemone import Response


@dataclass
class PlanState:
	"""What the strategy remembers about one agent between ticks."""

	plan_id: str | None = None
	plan_desc: str | None = None
	since: int = 0
	health: int | None = None
	damage_asked: int | None = None
	note: str = "you have no plan"


class PlanStrategy:
	"""Ask for a plan, then follow it without further model calls."""

	name = "plan"
	question_kind = "plan"

	def new_state(self) -> PlanState:
		"""Start an agent with no plan."""
		return PlanState()

	def _continue(self, snapshot: Snapshot, state: PlanState) -> Step | None:
		if state.plan_id == WAIT:
			stay = fallback(snapshot.options)
			return Step(stay, option_id_for(stay, snapshot.options))
		return next_step(snapshot, state.plan_id) if state.plan_id else None

	def _trigger(
		self,
		snapshot: Snapshot,
		state: PlanState,
		step: Step | None,
		*,
		interval: int,
		damage_cooldown: int,
	) -> str | None:
		"""Why the model must be asked this tick, or None to keep following."""
		if state.plan_id is None:
			return state.note
		if step is None:
			return "your plan is no longer possible"
		lost = (state.health or 0) - snapshot.health
		recent = (
			state.damage_asked is not None and snapshot.tick - state.damage_asked < damage_cooldown
		)
		if lost > 0 and not recent:
			state.damage_asked = snapshot.tick
			empty = " and ".join(k for k in ("food", "water") if getattr(snapshot, k) == 0)
			return f"you took {lost} damage" + (f" while out of {empty}" if empty else "")
		if snapshot.tick - state.since >= interval:
			return f"you have followed this plan for {interval} ticks"
		return None

	def request(
		self,
		snapshot: Snapshot,
		state: PlanState,
		*,
		interval: int = INTERVAL,
		damage_cooldown: int = DAMAGE_COOLDOWN,
	) -> DecisionRequest | None:
		"""Ask when there is no usable plan or something has changed."""
		step = self._continue(snapshot, state)
		trigger = self._trigger(
			snapshot, state, step, interval=interval, damage_cooldown=damage_cooldown
		)
		state.health = snapshot.health
		if trigger is None:
			return None
		return DecisionRequest(
			self.question_kind, plans(snapshot), trigger, current_plan_desc=state.plan_desc
		)

	def follow(self, snapshot: Snapshot, state: PlanState, *, source: str = "plan") -> Decision:
		"""Take the plan's step; a finished plan leaves the agent without one."""
		step = self._continue(snapshot, state)
		if step is None:
			action = fallback(snapshot.options)
			return Decision(action, source, option_id_for(action, snapshot.options))
		plan_id = state.plan_id
		if step.finished:
			state.plan_id, state.plan_desc, state.note = None, None, "your plan finished"
		option_id = step.option_id or option_id_for(step.action, snapshot.options)
		return Decision(step.action, source, option_id, plan_id=plan_id)

	def resolve(
		self,
		snapshot: Snapshot,
		state: PlanState,
		request: DecisionRequest,
		response: Response,
		questions: dict[str, dict],
	) -> Decision:
		"""Record the chosen plan, put together from the plan answer and any trade
		follow-ups, and act on the first step of it."""
		answers = {name: response.choice(name) for name in questions}
		choice = resolve_plan(answers, request.menu)
		descs = {
			**questions[PLAN_QUESTION]["criteria"],
			**{p.plan_id: p.desc for p in request.menu},
		}
		confidence = response.confidence(PLAN_QUESTION)
		if choice is None:
			state.plan_id, state.note = None, "your last answer was not one of the plans"
			action = fallback(snapshot.options)
			return Decision(
				action,
				"model",
				option_id_for(action, snapshot.options),
				confidence=confidence,
				error=f"answers {answers!r} are not one of the offered plans",
				trigger=request.trigger,
			)
		state.plan_id, state.plan_desc, state.since = choice, descs.get(choice), snapshot.tick
		decision = self.follow(snapshot, state, source="model")
		decision.trigger = request.trigger
		decision.confidence = confidence
		return decision
