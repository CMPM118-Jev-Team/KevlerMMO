"""Pure helpers for the Kev plan-data pipeline.

Keep cleaning, deduplication and split logic free of nmmo and torch imports so
it stays in the fast test lane.
"""

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

#: Follow-up questions that belong to each trade-group plan head. Jev's request
#: includes follow-ups for every group in the menu, but only the chosen group's
#: answers matter; labels on the others are arbitrary defaults.
FOLLOW: dict[str, tuple[str, ...]] = {
	"sell": ("sell_item", "sell_price"),
	"buy": ("buy_listing",),
	"give": ("give_item", "give_to"),
	"give_gold": ("give_gold_to", "give_gold_amount"),
	"destroy": ("destroy_item",),
}


def read_jsonl(path: Path | str) -> Iterator[dict]:
	"""Yield each non-empty JSONL record from ``path``."""
	with Path(path).open(encoding="utf-8") as handle:
		for line in handle:
			if line.strip():
				yield json.loads(line)


def write_jsonl(path: Path | str, records: Iterable[dict]) -> int:
	"""Write ``records`` as JSONL to ``path`` and return the row count."""
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	count = 0
	with path.open("w", encoding="utf-8") as handle:
		for record in records:
			handle.write(json.dumps(record, ensure_ascii=False) + "\n")
			count += 1
	return count


def _follow_position(name: str) -> int:
	"""1-based position of a follow-up label inside a ``plan_id`` colon tuple."""
	for names in FOLLOW.values():
		if name in names:
			return names.index(name) + 1
	raise KeyError(name)


def clean_questions(questions: dict, plan_id: str) -> dict | None:
	"""Keep the plan and only the chosen trade group's follow-up questions.

	Return ``None`` when a present follow-up label disagrees with the matching
	positional component of ``plan_id``.
	"""
	plan_label = questions["plan"]["label"]
	parts = plan_id.split(":")
	for name in FOLLOW.get(plan_label, ()):
		if name not in questions:
			continue
		pos = _follow_position(name)
		if len(parts) <= pos or parts[pos] != str(questions[name]["label"]):
			return None
	return {
		"plan": questions["plan"],
		**{name: questions[name] for name in FOLLOW.get(plan_label, ()) if name in questions},
	}


def record_key(record: dict) -> str:
	"""Stable identity of a cleaned record: state plus the plan question."""
	payload = json.dumps(record["state"], sort_keys=True) + json.dumps(
		record["questions"]["plan"], sort_keys=True
	)
	return hashlib.sha1(payload.encode()).hexdigest()


def clean_record(record: dict) -> dict:
	"""Drop unrelated trade follow-ups from one error-free record."""
	questions = record["questions"]
	plan_label = questions["plan"]["label"]
	plan_id = record.get("plan", plan_label)
	cleaned_questions = clean_questions(questions, plan_id)
	if cleaned_questions is None:
		raise ValueError(f"follow-up labels disagree with plan {plan_id!r}")
	return {"state": record["state"], "questions": cleaned_questions}


def clean_records(records: Iterable[dict]) -> tuple[list[dict], dict[str, int]]:
	"""Clean records, dropping errors, invalid labels and duplicates.

	Returns the cleaned records in input order and counters ``bad``, ``dups``,
	``kept_q`` and ``dropped_q``.
	"""
	seen: set[str] = set()
	cleaned: list[dict] = []
	stats = {"bad": 0, "dups": 0, "kept_q": 0, "dropped_q": 0}
	for record in records:
		if record.get("error") is not None:
			stats["bad"] += 1
			continue
		questions = record["questions"]
		plan_label = questions["plan"]["label"]
		plan_id = record.get("plan", plan_label)
		cleaned_questions = clean_questions(questions, plan_id)
		if cleaned_questions is None:
			stats["bad"] += 1
			continue
		stats["dropped_q"] += len(questions) - len(cleaned_questions)
		stats["kept_q"] += len(cleaned_questions)
		item = {"state": record["state"], "questions": cleaned_questions}
		key = record_key(item)
		if key in seen:
			stats["dups"] += 1
			continue
		seen.add(key)
		cleaned.append(item)
	return cleaned, stats


def split_records(
	records: list[dict], train: int = 30000, val: int = 2000
) -> dict[str, list[dict]]:
	"""Split shuffled records into contiguous train, val and rest slices."""
	if len(records) < train + val:
		raise ValueError(f"need at least {train + val} records, got {len(records)}")
	return {
		"train": records[:train],
		"val": records[train : train + val],
		"rest": records[train + val :],
	}
