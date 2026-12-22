"""Prompt packs: every piece of wording Jev reads, as data, for prompt autoregression.

A pack has three parts the optimizer may edit, one part per candidate:

- ``instructions``: the plan question's instructions.
- ``hints``: a sentence appended to a plan's description, keyed by plan kind
  (``forage``, ``attack``, ``sell``...); the description itself (distance, offset)
  is kept, so the menu still says where each plan goes.
- ``trade``: the instructions of a trade follow-up question (``sell_price``...).

The state, the plan menu and the decision strategy stay fixed, so a score
difference comes from the wording alone. Pure: no nmmo, model or network.
"""

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from llm_harness.perception import Snapshot
from llm_harness.plans import PLACES, PLAN_QUESTION, TRADES, WAIT, Plan, plan_questions
from llm_harness.prompts.context import PromptContext
from llm_harness.prompts.questions import ActionQuestionBuilder, PlanQuestionBuilder
from llm_harness.prompts.renderers import JsonStateRenderer
from llm_harness.prompts.strategies import PromptStrategy

BASE_INSTRUCTIONS = plan_questions(())[PLAN_QUESTION]["instructions"]
MIN_RATIO, MAX_RATIO = 0.3, 1.6  # allowed instructions length, relative to the reference
MAX_HINT, MAX_TRADE = 160, 300  # characters per hint / per trade instruction
PARTS = ("instructions", "hints", "trade")
#: Top-level keys of the JSON state; a backticked name must start with one.
_FIRST = ("tick", "horizon", "ticks_left", "you", "task", "reward_last_tick", "map", "entities")
STATE_KEYS = frozenset((*_FIRST, "inventory", "market", "your_sales", "legal", "history", "plan"))
#: Plan kinds: the part of a plan id before ``:`` (``attack:12`` -> ``attack``).
PLAN_IDS = frozenset((*PLACES, "attack", "flee", "use", WAIT, *TRADES))
TRADE_QUESTIONS = frozenset(name for _, details in TRADES.values() for name, _ in details)
REQUIRED = ("`you`", "`task.text`")


def base_pack(instructions: str = BASE_INSTRUCTIONS) -> dict:
	"""The current wording: the given instructions, no hints, default trade questions."""
	return {"instructions": instructions, "hints": {}, "trade": {}}


def as_pack(entry: Mapping) -> dict:
	"""The pack of a history entry; entries from before packs only have instructions."""
	return entry.get("pack") or base_pack(entry["instructions"])


@dataclass(frozen=True)
class TunedPlanQuestionBuilder(PlanQuestionBuilder):
	"""The standard plan question with a pack's wording applied."""

	instructions: str
	hints: tuple[tuple[str, str], ...] = ()
	trade: tuple[tuple[str, str], ...] = ()

	def build(
		self, menu: tuple[Plan, ...], context: PromptContext, snapshot: Snapshot | None = None
	) -> dict[str, dict]:
		"""Return the plan question and trade follow-ups with the pack's wording."""
		questions = super().build(menu, context, snapshot)
		plan = questions[PLAN_QUESTION]
		plan["instructions"] = self.instructions
		hints = dict(self.hints)
		plan["criteria"] = {
			pid: f"{desc} {hints[pid.split(':')[0]]}" if pid.split(":")[0] in hints else desc
			for pid, desc in plan["criteria"].items()
		}
		for name, text in self.trade:
			if name in questions:
				questions[name]["instructions"] = text
		return questions


def tuned_strategy(name: str, pack: str | Mapping) -> PromptStrategy:
	"""A ``full-json`` strategy using a pack (or plain instructions) for the plan question."""
	pack = base_pack(pack) if isinstance(pack, str) else pack
	builder = TunedPlanQuestionBuilder(
		pack["instructions"],
		tuple(sorted(pack.get("hints", {}).items())),
		tuple(sorted(pack.get("trade", {}).items())),
	)
	return PromptStrategy(
		name, JsonStateRenderer(), {"plan": builder, "action": ActionQuestionBuilder()}
	)


def _text_errors(text: str, banned: Iterable[str]) -> list[str]:
	"""Backticked names that are neither state fields nor plan ids, and task names."""
	errors = [
		f"`{name}` is not a field of the state"
		for name in re.findall(r"`([^`]+)`", text)
		if name.split(".")[0] not in STATE_KEYS and name.split(":")[0] not in PLAN_IDS
	]
	lowered = text.lower()
	return errors + [f"names a benchmark task: {b!r}" for b in banned if b.lower() in lowered]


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
	return errors + _text_errors(text, banned)


def check_pack(pack: Mapping, reference: Mapping, banned: Iterable[str] = ()) -> list[str]:
	"""Reasons a pack must not be sent to Jev; checks every part against its limits."""
	banned = list(banned)
	errors = check_instructions(pack["instructions"], reference["instructions"], banned)
	for part, keys, limit in (("hints", PLAN_IDS, MAX_HINT), ("trade", TRADE_QUESTIONS, MAX_TRADE)):
		for key, text in pack.get(part, {}).items():
			if key not in keys:
				errors.append(f"{part}: {key!r} is not one of {sorted(keys)}")
			elif not isinstance(text, str) or not 0 < len(text) <= limit:
				errors.append(f"{part}: {key!r} must be 1-{limit} characters")
			else:
				errors += [f"{part}: {key!r}: {e}" for e in _text_errors(text, banned)]
	return errors


def score(episodes: Sequence[Mapping]) -> float:
	"""0-100 over all agents: 70% task completion rate, 30% mean task progress."""
	agents = sum(e["agents"] for e in episodes)
	if not agents:
		return 0.0
	completed = sum(e["completed"] for e in episodes) / agents
	progress = sum(e["progress"] * e["agents"] for e in episodes) / agents
	return round(100 * (0.7 * completed + 0.3 * progress), 2)


def meta_prompt(
	history: Sequence[Mapping], failures: str, edit: str, part: str = "instructions", top_k: int = 6
) -> str:
	"""The optimizer's request: earlier packs, lowest score first, failures, the part to edit."""
	shown = sorted((h for h in history if not h.get("control")), key=lambda h: h["score"])[-top_k:]
	attempts = "\n\n".join(
		f"<attempt score={h['score']} deaths={h['deaths']} calls={h['calls']} "
		f"edited={h.get('part', 'start')}>\n<pack>{json.dumps(as_pack(h))}</pack>\n</attempt>"
		for h in shown
	)
	return (
		"Earlier prompt packs and their scores, lowest first (0-100; 70% task completion, "
		f"30% task progress):\n\n{attempts}\n\nFailures of the best pack:\n{failures}\n\n"
		f'Write a pack that scores higher than every attempt. Change only the "{part}" part '
		f"of the best pack. Edit strategy: {edit}\n"
		"Return the whole pack as JSON inside <pack></pack>."
	)


def extract_pack(reply: str) -> dict | None:
	"""The last <pack> block of an optimizer reply as a dict, or None if it does not parse."""
	for block in reversed(re.findall(r"<pack>(.*?)</pack>", reply, re.S)):
		try:
			pack = json.loads(block)
		except json.JSONDecodeError:
			continue
		if isinstance(pack, dict):
			return pack
	return None


def merge_part(best: Mapping, reply: Mapping, part: str) -> dict | None:
	"""``best`` with ``part`` taken from the optimizer's reply; None if the reply lacks it."""
	if part not in reply or not isinstance(reply[part], type(best[part])):
		return None
	return {**best, part: reply[part]}
