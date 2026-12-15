"""Plan-question wording as data, for prompt autoregression.

``scripts/autoreg.py`` asks an optimizer model for new plan instructions, checks
them here, wraps them in a ``PromptStrategy`` and scores them with
``scripts/autoreg_eval.py``. Only the ``instructions`` text of the plan question
changes: the state, the plan menu and the decision strategy stay fixed, so a
score difference comes from the wording alone. Pure: no nmmo, model or network.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from llm_harness.perception import Snapshot
from llm_harness.plans import PLACES, Plan, plan_question
from llm_harness.prompts.context import PromptContext
from llm_harness.prompts.questions import ActionQuestionBuilder, PlanQuestionBuilder
from llm_harness.prompts.renderers import JsonStateRenderer
from llm_harness.prompts.strategies import PromptStrategy

BASE_INSTRUCTIONS = plan_question(())["instructions"]
MIN_RATIO, MAX_RATIO = 0.3, 1.6  # allowed length, relative to the reference text
#: Top-level keys of the JSON state; a backticked name must start with one.
_FIRST = ("tick", "horizon", "ticks_left", "you", "task", "reward_last_tick", "map", "entities")
STATE_KEYS = frozenset((*_FIRST, "inventory", "market", "legal", "history", "plan"))
#: Plan id prefixes (``forage``, ``attack:<id>``, ``sell:...``); naming a plan is allowed.
PLAN_IDS = frozenset(
	(*PLACES, "attack", "flee", "use", "stay", "sell", "buy", "give", "give_gold", "destroy")
)
REQUIRED = ("`you`", "`task.text`")


@dataclass(frozen=True)
class TunedPlanQuestionBuilder(PlanQuestionBuilder):
	"""The standard plan question with its instructions replaced."""

	instructions: str

	def build(
		self, menu: tuple[Plan, ...], context: PromptContext, snapshot: Snapshot | None = None
	) -> dict[str, dict]:
		"""Return the plan question for ``menu`` with the tuned instructions."""
		questions = super().build(menu, context, snapshot)
		for question in questions.values():
			question["instructions"] = self.instructions
		return questions


def tuned_strategy(name: str, instructions: str) -> PromptStrategy:
	"""A ``full-json`` strategy whose plan question uses ``instructions``."""
	builders = {"plan": TunedPlanQuestionBuilder(instructions), "action": ActionQuestionBuilder()}
	return PromptStrategy(name, JsonStateRenderer(), builders)


def check_instructions(
	text: str, reference: str = BASE_INSTRUCTIONS, banned: Iterable[str] = ()
) -> list[str]:
	"""Reasons ``text`` must not be sent to Jev; an empty list means it may be."""
	if not text.strip():
		return ["the instructions are empty"]
	errors = []
	ratio = len(text) / max(1, len(reference))
	if not MIN_RATIO <= ratio <= MAX_RATIO:
		errors.append(f"length is {ratio:.2f}x the reference ({MIN_RATIO}-{MAX_RATIO}x allowed)")
	errors += [f"must mention {name}" for name in REQUIRED if name not in text]
	for name in re.findall(r"`([^`]+)`", text):
		if name.split(".")[0] not in STATE_KEYS and name.split(":")[0] not in PLAN_IDS:
			errors.append(f"`{name}` is not a field of the state")
	lowered = text.lower()
	errors += [f"names a benchmark task: {b!r}" for b in banned if b.lower() in lowered]
	return errors


def score(episodes: Sequence[Mapping]) -> float:
	"""0-100 over all agents: 70% task completion rate, 30% mean task progress."""
	agents = sum(e["agents"] for e in episodes)
	if not agents:
		return 0.0
	completed = sum(e["completed"] for e in episodes) / agents
	progress = sum(e["progress"] * e["agents"] for e in episodes) / agents
	return round(100 * (0.7 * completed + 0.3 * progress), 2)


def meta_prompt(history: Sequence[Mapping], failures: str, edit: str, top_k: int = 6) -> str:
	"""The optimizer's request: earlier instructions, lowest score first, then failures."""
	shown = sorted(history, key=lambda h: h["score"])[-top_k:]
	attempts = "\n\n".join(
		f"<attempt score={h['score']} deaths={h['deaths']} calls={h['calls']}>\n"
		f"<instructions>{h['instructions']}</instructions>\n</attempt>"
		for h in shown
	)
	return (
		"Earlier instructions and their scores, lowest first (0-100; 70% task completion, "
		f"30% task progress):\n\n{attempts}\n\nFailures of the best instructions:\n{failures}\n\n"
		f"Write new instructions that score higher than every attempt. Edit strategy: {edit}\n"
		"Return only the new text inside <instructions></instructions>."
	)


def extract(reply: str) -> str | None:
	"""The last non-empty <instructions> block in an optimizer reply."""
	blocks = [b.strip() for b in re.findall(r"<instructions>(.*?)</instructions>", reply, re.S)]
	blocks = [b for b in blocks if b]
	return blocks[-1] if blocks else None
