"""Pure Kev training-pipeline helpers: cleaning, dedupe, splits and sampling."""

import pytest

from training.pipeline import (
	clean_questions,
	clean_record,
	clean_records,
	record_key,
	split_records,
)
from training.sample_plan_data import mix_lines, weighted_sample


def plan_question(label: str) -> dict:
	return {"type": "choice", "criteria": {label: label}, "label": label}


def record(plan_label: str, plan_id: str, **follow: str) -> dict:
	questions = {"plan": plan_question(plan_label)}
	for name, label in follow.items():
		questions[name] = {"type": "choice", "criteria": {label: label}, "label": label}
	return {"state": {"tick": 1}, "questions": questions, "plan": plan_id}


def test_clean_questions_keeps_only_the_chosen_trade_group():
	questions = {
		"plan": plan_question("sell"),
		"sell_item": {"label": "3"},
		"sell_price": {"label": "5"},
		"buy_listing": {"label": "1"},
		"destroy_item": {"label": "0"},
	}
	cleaned = clean_questions(questions, "sell:3:5")
	assert set(cleaned) == {"plan", "sell_item", "sell_price"}
	assert cleaned["plan"]["label"] == "sell"


def test_clean_questions_allows_absent_followups_and_rejects_mismatch():
	questions = {"plan": plan_question("sell"), "sell_price": {"label": "5"}}
	assert set(clean_questions(questions, "sell:0:5")) == {"plan", "sell_price"}
	assert clean_questions(questions, "sell:0:9") is None


def test_clean_questions_keeps_non_trade_plans_unchanged():
	questions = {"plan": plan_question("forage"), "unrelated": {"label": "x"}}
	cleaned = clean_questions(questions, "forage")
	assert set(cleaned) == {"plan"}


def test_clean_record_preserves_state_and_raises_on_bad_labels():
	cleaned = clean_record(record("buy", "buy:2", buy_listing="2", sell_item="0"))
	assert set(cleaned["questions"]) == {"plan", "buy_listing"}
	assert cleaned["state"] == {"tick": 1}
	with pytest.raises(ValueError, match="follow-up labels disagree"):
		clean_record(record("buy", "buy:2", buy_listing="9"))


def test_clean_records_drops_errors_invalid_and_duplicates():
	good = record("buy", "buy:2", buy_listing="2")
	duplicate = record("buy", "buy:2", buy_listing="2", sell_item="0")
	bad = record("buy", "buy:2", buy_listing="9")
	error = {**record("buy", "buy:2", buy_listing="2"), "error": "boom"}
	cleaned, stats = clean_records([good, duplicate, bad, error])
	assert len(cleaned) == 1
	assert stats == {"bad": 2, "dups": 1, "kept_q": 4, "dropped_q": 1}
	assert record_key(cleaned[0]) == record_key(good)


def test_split_records_uses_contiguous_train_val_rest_slices():
	records = [{"id": index} for index in range(8)]
	splits = split_records(records, train=4, val=2)
	assert [row["id"] for row in splits["train"]] == [0, 1, 2, 3]
	assert [row["id"] for row in splits["val"]] == [4, 5]
	assert [row["id"] for row in splits["rest"]] == [6, 7]
	with pytest.raises(ValueError, match="need at least 6 records"):
		split_records(records[:5], train=4, val=2)


def test_mix_lines_respects_counts_and_shuffles_deterministically(tmp_path):
	first = tmp_path / "a.jsonl"
	second = tmp_path / "b.jsonl"
	first.write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")
	second.write_text('{"id": 3}\n', encoding="utf-8")
	assert mix_lines([f"{first}:1", str(second)]) == ['{"id": 1}', '{"id": 3}']
	with pytest.raises(ValueError, match="has 2 rows, need 5"):
		mix_lines([f"{first}:5"])


def test_weighted_sample_is_seeded_and_proportional_to_weight():
	rows = [{"weight": 1}, {"weight": 0}]
	assert weighted_sample(rows, size=20, seed=7) == [0] * 20
	rows = [{"weight": 1}, {"weight": 1}, {"weight": 8}]
	drawn = weighted_sample(rows, size=200, seed=3)
	assert drawn == weighted_sample(rows, size=200, seed=3)
	assert drawn.count(2) > drawn.count(0) + drawn.count(1)
	with pytest.raises(ValueError, match="no plan decisions"):
		weighted_sample([], size=1)
