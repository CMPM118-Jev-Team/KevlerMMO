"""One policy: Jev chooses a plan, and code carries it out over the next ticks.

Jev is an evaluator, not an agent. It has no memory of the previous tick and no
world model, so the policy keeps each agent's current plan and asks Jev only when
there is something to decide: the agent has no plan, its plan finished or became
impossible, it took damage, or it has followed the same plan for ``interval`` ticks.
Every other tick the plan runner returns the next legal action without a request.
There are no automatic survival rules: eating, drinking a potion and fleeing are
plans Jev chooses like any other.
"""

from dataclasses import dataclass, field

from llm_harness.actions import fallback, option_id_for
from llm_harness.perception import Snapshot
from llm_harness.plans import PLAN_QUESTION, WAIT, plans
from llm_harness.prompts import PromptBundle, PromptStrategy, build
from llm_harness.runner import Step, next_step
from llm_harness.systemone import Response, SystemOneClient

INTERVAL = 10  # ticks on one plan before Jev is asked again
DAMAGE_COOLDOWN = 3  # at most one "you took damage" question per this many ticks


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
	plan_id: str | None = None
	trigger: str | None = None
	bundle: PromptBundle | None = None


@dataclass
class _Agent:
	"""What the policy remembers about one agent between ticks."""

	plan_id: str | None = None
	plan_desc: str | None = None
	since: int = 0
	health: int | None = None
	damage_asked: int | None = None
	note: str = "you have no plan"


class SystemOnePolicy:
	"""Follow each agent's plan; ask System One for a new one when something changes."""

	def __init__(
		self,
		client: SystemOneClient | None = None,
		*,
		entity_limit: int = 20,
		interval: int = INTERVAL,
		strategy: str | PromptStrategy = "full-json",
	) -> None:
		self.client = client
		self.entity_limit = entity_limit
		self.interval = interval
		self.strategy = strategy
		self.agents: dict[int, _Agent] = {}

	def act(self, snapshot: Snapshot) -> Decision:
		"""Decide one tick for one agent."""
		me = self.agents.setdefault(snapshot.agent_id, _Agent())
		step = self._continue(snapshot, me)
		trigger = self._trigger(snapshot, me, step)
		me.health = snapshot.health
		if trigger is None:
			return self._follow(snapshot, me, step, "plan")
		return self._ask(snapshot, me, trigger)

	def _continue(self, snapshot: Snapshot, me: _Agent) -> Step | None:
		if me.plan_id == WAIT:
			return Step(
				fallback(snapshot.options),
				option_id_for(fallback(snapshot.options), snapshot.options),
			)
		return next_step(snapshot, me.plan_id) if me.plan_id else None

	def _trigger(self, snapshot: Snapshot, me: _Agent, step: Step | None) -> str | None:
		"""Why Jev must be asked this tick, or None to keep following the plan."""
		if me.plan_id is None:
			return me.note
		if step is None:
			return "your plan is no longer possible"
		lost = (me.health or 0) - snapshot.health
		recent = me.damage_asked is not None and snapshot.tick - me.damage_asked < DAMAGE_COOLDOWN
		if lost > 0 and not recent:
			me.damage_asked = snapshot.tick
			empty = " and ".join(k for k in ("food", "water") if getattr(snapshot, k) == 0)
			return f"you took {lost} damage" + (f" while out of {empty}" if empty else "")
		if snapshot.tick - me.since >= self.interval:
			return f"you have followed this plan for {self.interval} ticks"
		return None

	def _ask(self, snapshot: Snapshot, me: _Agent, trigger: str) -> Decision:
		menu = plans(snapshot)
		bundle = build(
			snapshot,
			menu,
			strategy=self.strategy,
			entity_limit=self.entity_limit,
			trigger=trigger,
			current_plan_desc=me.plan_desc,
		)
		state, questions = bundle.state, bundle.questions
		if not menu:  # nothing to choose: stay, and look again next tick at no cost
			action = fallback(snapshot.options)
			return Decision(
				action, "idle", option_id_for(action, snapshot.options), trigger=trigger
			)
		if self.client is None:
			raise RuntimeError("SystemOnePolicy needs a client when there are plans to choose")
		response = self.client.system_one(state, questions)
		choice = response.choice(PLAN_QUESTION)
		chosen = questions[PLAN_QUESTION]["criteria"]
		extra = {
			"response": response,
			"state": state,
			"questions": questions,
			"bundle": bundle,
			"confidence": response.confidence(PLAN_QUESTION),
		}
		if choice not in chosen:
			me.plan_id, me.note = None, "your last answer was not one of the plans"
			action = fallback(snapshot.options)
			error = f"answer {choice!r} is not one of the offered plans"
			return Decision(
				action,
				"model",
				option_id_for(action, snapshot.options),
				error=error,
				trigger=trigger,
				**extra,
			)
		me.plan_id, me.plan_desc, me.since = choice, chosen.get(choice), snapshot.tick
		decision = self._follow(snapshot, me, self._continue(snapshot, me), "model", trigger)
		for key, value in extra.items():
			setattr(decision, key, value)
		return decision

	def _follow(self, snapshot, me: _Agent, step: Step, source: str, trigger=None) -> Decision:
		"""Take the plan's step; a finished plan leaves the agent without one."""
		plan_id = me.plan_id
		if step.finished:
			me.plan_id, me.plan_desc, me.note = None, None, "your plan finished"
		option_id = step.option_id or option_id_for(step.action, snapshot.options)
		return Decision(step.action, source, option_id, plan_id=plan_id, trigger=trigger)
