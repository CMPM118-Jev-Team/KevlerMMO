"""Higher-level layers of prompt autoregression: the supervisor and the meta-optimizer.

After each generation of ``scripts/autoreg.py``:

- The **supervisor** reads run-health numbers (control replay noise, Jev errors,
  rejected candidates, budget, train/score lineage) and returns a verdict. Only
  bounded settings may change: margin, children per generation, which pack part
  to edit, reverting to an earlier pack, or stopping.
- The **meta-optimizer** reads how each edit strategy did and rewrites the
  strategy list and a short note added to the optimizer's instructions.

Both answer in JSON; everything they return is validated and clamped here, so a
bad reply can never change code, tasks, seeds or the budget. Pure: no network.
"""

import json
import re
from collections.abc import Iterable, Mapping, Sequence

from llm_harness.prompts.autoreg import PARTS

BOUNDS = {"margin": (1.0, 15.0), "children": (1, 4)}
VERDICTS = ("continue", "adjust", "stop")
MIN_STRATEGIES, MAX_STRATEGIES, MAX_STRATEGY, MAX_GUIDANCE = 2, 6, 240, 800


def parse_json(reply: str) -> dict | None:
	"""The last JSON object in a reply (bare or inside a ```json fence), or None."""
	for block in reversed(re.findall(r"\{.*\}", reply, re.S)):
		try:
			data = json.loads(block)
		except json.JSONDecodeError:
			continue
		if isinstance(data, dict):
			return data
	return None


def lineage(history: Sequence[Mapping]) -> str:
	"""One line per scored entry, oldest first: what was edited and how it scored."""
	return "\n".join(
		f"{h['id']}: parent {h.get('parent', '-')}, edited {h.get('part', '-')}, "
		f"score {h['score']}, deaths {h['deaths']}, calls {h['calls']}, errors {h.get('errors', 0)}"
		+ (" (control replay of the best)" if h.get("control") else "")
		for h in history
	)


def health(
	history: Sequence[Mapping],
	gen: int,
	best: Mapping,
	settings: Mapping,
	rejected: int,
	budget: int,
) -> dict:
	"""Run-health numbers for generation ``gen``; ``noise`` compares the control to the best."""
	entries = [h for h in history if h.get("gen") == gen]
	control = next((h for h in entries if h.get("control")), None)
	children = [h for h in entries if not h.get("control")]
	used = sum(h["calls"] for h in history)
	return {
		"generation": gen,
		"best": {"id": best["id"], "score": best["score"]},
		"children": [{"id": h["id"], "part": h.get("part"), "score": h["score"]} for h in children],
		"control_score": control["score"] if control else None,
		"noise": round(abs(control["score"] - best["score"]), 2) if control else None,
		"rejected_candidates": rejected,
		"jev_errors": sum(h.get("errors", 0) for h in entries),
		"jev_calls_used": used,
		"jev_call_budget": budget,
		"settings": dict(settings),
	}


def review_request(stats: Mapping, history: Sequence[Mapping]) -> str:
	"""The supervisor's request: health numbers, then the full lineage."""
	return (
		f"Run health after this generation:\n{json.dumps(stats, indent=1)}\n\n"
		f"Every scored pack so far:\n{lineage(history)}\n\n"
		"Answer with one JSON object: "
		'{"verdict": "continue|adjust|stop", "notes": "<why, 1-3 sentences>", '
		'"set": {"margin": <1-15>, "children": <1-4>}, '
		'"focus": "instructions|hints|trade|null", "revert_to": "<entry id or null>"}. '
		"Leave out what should not change."
	)


def parse_review(reply: str, ids: Iterable[str]) -> dict:
	"""The supervisor's answer, keeping only allowed fields with values clamped to bounds."""
	data = parse_json(reply) or {}
	verdict = data.get("verdict") if data.get("verdict") in VERDICTS else "continue"
	review: dict = {"verdict": verdict, "notes": str(data.get("notes", ""))[:500], "set": {}}
	for key, (low, high) in BOUNDS.items():
		value = (data.get("set") or {}).get(key)
		if isinstance(value, int | float) and not isinstance(value, bool):
			value = min(max(value, low), high)
			review["set"][key] = int(value) if isinstance(low, int) else float(value)
	if data.get("focus") in PARTS or ("focus" in data and data["focus"] is None):
		review["focus"] = data["focus"]  # None clears the focus: parts rotate again
	if data.get("revert_to") in set(ids):
		review["revert_to"] = data["revert_to"]
	return review


def strategy_stats(history: Sequence[Mapping]) -> list[dict]:
	"""For each edit strategy used: tries, how many beat their parent, and the mean change."""
	scores = {h["id"]: h["score"] for h in history}
	stats: dict[str, dict] = {}
	for h in history:
		if h.get("control") or h.get("edit") is None or h.get("parent") not in scores:
			continue
		row = stats.setdefault(
			h["edit"], {"strategy": h["edit"], "tries": 0, "better": 0, "deltas": []}
		)
		delta = h["score"] - scores[h["parent"]]
		row["tries"] += 1
		row["better"] += delta > 0
		row["deltas"].append(delta)
	return [
		{
			**{k: v for k, v in row.items() if k != "deltas"},
			"mean_change": round(sum(row["deltas"]) / len(row["deltas"]), 2),
		}
		for row in stats.values()
	]


def meta_request(strategies: Sequence[str], guidance: str, stats: Sequence[Mapping]) -> str:
	"""The meta-optimizer's request: current strategies, their results and the current note."""
	return (
		"You tune the optimizer that rewrites Jev's prompt pack. Current edit strategies "
		f"(one is given to each candidate in turn):\n{json.dumps(list(strategies), indent=1)}\n\n"
		f"How each strategy did (score change versus its parent pack):\n{json.dumps(list(stats), indent=1)}\n\n"
		f"Current note added to the optimizer's instructions: {guidance or '(none)'}\n\n"
		f"Rewrite the strategies ({MIN_STRATEGIES}-{MAX_STRATEGIES}, each under {MAX_STRATEGY} "
		"characters): keep what worked, replace what did not, and add new ideas. Write a note "
		f"(under {MAX_GUIDANCE} characters) with lessons for the optimizer. Never name a task. "
		'Answer with one JSON object: {"strategies": [...], "guidance": "...", "why": "..."}.'
	)


def parse_meta(reply: str, banned: Iterable[str] = ()) -> tuple[list[str], str, list[str]]:
	"""(strategies, guidance, errors); errors is non-empty when the answer must be ignored."""
	data = parse_json(reply) or {}
	strategies, guidance = data.get("strategies"), data.get("guidance", "")
	errors = []
	if not isinstance(strategies, list) or not MIN_STRATEGIES <= len(strategies) <= MAX_STRATEGIES:
		errors.append(f"need {MIN_STRATEGIES}-{MAX_STRATEGIES} strategies")
		strategies = []
	if any(not isinstance(s, str) or not 0 < len(s) <= MAX_STRATEGY for s in strategies):
		errors.append(f"each strategy must be 1-{MAX_STRATEGY} characters")
	if not isinstance(guidance, str) or len(guidance) > MAX_GUIDANCE:
		errors.append(f"guidance must be text under {MAX_GUIDANCE} characters")
		guidance = ""
	text = " ".join([*map(str, strategies), str(guidance)]).lower()
	errors += [f"names a benchmark task: {b!r}" for b in banned if b.lower() in text]
	return list(strategies), guidance, errors
