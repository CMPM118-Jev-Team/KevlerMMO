"""Swappable decision strategies for the System One harness.

A decision strategy owns *what* is decided: the menu the model chooses from,
the question kind the prompt must build, how a typed answer becomes an action,
and any state kept between ticks. Prompt strategies own presentation instead,
so the two axes compose freely. This module is pure: no nmmo, model or network
imports.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol

from llm_harness.perception import Snapshot
from llm_harness.prompts import PromptBundle
from llm_harness.systemone import Response

INTERVAL = 10  # ticks on one plan before the model is asked again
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
	decision_strategy: str | None = None


@dataclass(frozen=True)
class DecisionRequest:
	"""One model question: a menu, the kind of question to build, and why now."""

	kind: str
	menu: tuple
	trigger: str | None = None
	current_plan_desc: str | None = None


class DecisionStrategy(Protocol):
	"""One way of turning observations into model questions and actions."""

	name: str
	question_kind: str

	def new_state(self) -> Any:
		"""Per-agent state kept between ticks."""
		...

	def request(
		self,
		snapshot: Snapshot,
		state: Any,
		*,
		interval: int = INTERVAL,
		damage_cooldown: int = DAMAGE_COOLDOWN,
	) -> DecisionRequest | None:
		"""The question to ask, or None to act without a model call."""
		...

	def follow(self, snapshot: Snapshot, state: Any, *, source: str = "plan") -> Decision:
		"""Act without asking the model."""
		...

	def resolve(
		self,
		snapshot: Snapshot,
		state: Any,
		request: DecisionRequest,
		response: Response,
		questions: dict[str, dict],
	) -> Decision:
		"""Turn a typed answer into this tick's action."""
		...


_STRATEGIES: dict[str, DecisionStrategy] = {}


def register(strategy: DecisionStrategy) -> DecisionStrategy:
	"""Register a strategy by name; returns it so it can be used as a decorator."""
	_STRATEGIES[strategy.name] = strategy
	return strategy


def get(name: str | DecisionStrategy) -> DecisionStrategy:
	"""Resolve a strategy name or return a strategy object unchanged."""
	if not isinstance(name, str):
		return name
	if name not in _STRATEGIES:
		raise KeyError(f"unknown decision strategy {name!r}; known: {sorted(_STRATEGIES)}")
	return _STRATEGIES[name]


def preview_request(snapshot: Snapshot, strategy: str | DecisionStrategy) -> DecisionRequest | None:
	"""The request a strategy would make from a fresh state, for ``--show-state``."""
	resolved = get(strategy)
	return resolved.request(snapshot, resolved.new_state())
