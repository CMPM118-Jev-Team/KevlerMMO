"""Prompt packs, supervisor and meta-optimizer: only wording and bounded settings change."""

import json

from llm_harness_fixtures import make_snapshot

from llm_harness.plans import PLAN_QUESTION, Plan, plan_questions, plans
from llm_harness.prompts import build
from llm_harness.prompts.autoreg import (
	BASE_INSTRUCTIONS,
	STATE_KEYS,
	TunedPlanQuestionBuilder,
	as_pack,
	base_pack,
	check_instructions,
	check_pack,
	extract_pack,
	merge_part,
	meta_prompt,
	score,
	tuned_strategy,
)
from llm_harness.prompts.autoreg_review import (
	health,
	parse_meta,
	parse_review,
	strategy_stats,
)

GOOD = BASE_INSTRUCTIONS + " Drink before `you.water` reaches 30."


def test_tuned_strategy_changes_only_the_wording():
	snapshot = make_snapshot()
	menu = plans(snapshot)
	pack = {**base_pack(GOOD), "hints": {"attack": "Only when `you.health` is above 50."}}

	tuned = build(snapshot, menu, strategy=tuned_strategy("t", pack), trigger="debug")
	base = build(snapshot, menu, trigger="debug")

	assert tuned.state == base.state
	assert set(base.state) <= STATE_KEYS  # fails when the state gains a field the check rejects
	plan, original = tuned.questions[PLAN_QUESTION], plan_questions(menu)[PLAN_QUESTION]
	assert plan["instructions"] == GOOD
	assert (
		plan["criteria"]["attack:9"]
		== original["criteria"]["attack:9"] + " " + pack["hints"]["attack"]
	)
	assert plan["criteria"]["stay"] == original["criteria"]["stay"]


def test_trade_follow_up_wording_is_replaced():
	menu = tuple(Plan(f"destroy:{i}", "trade", "Destroy", 0, labels=(f"item {i}",)) for i in (0, 1))

	questions = TunedPlanQuestionBuilder(
		"x", trade=(("destroy_item", "Destroy the worst one."),)
	).build(menu, None)

	assert questions["destroy_item"]["instructions"] == "Destroy the worst one."
	assert as_pack({"instructions": "x"}) == base_pack("x")


def test_checks_accept_current_wording_and_plan_ids():
	assert check_instructions(BASE_INSTRUCTIONS) == []
	assert check_instructions(GOOD + " Prefer `flee` or `attack:<id>` over `stay`.") == []
	assert check_pack(base_pack(GOOD), base_pack()) == []


def test_checks_reject_bad_wording():
	assert check_instructions("  ") == ["the instructions are empty"]
	assert any("length" in e for e in check_instructions("Pick for `you` and `task.text`."))
	assert any("is not a field" in e for e in check_instructions(GOOD + " Use `mana.level`."))
	assert any(
		"benchmark task" in e
		for e in check_instructions(GOOD + " Eat 3 food.", banned=["Eat 3 food"])
	)
	bad = {
		**base_pack(),
		"hints": {"teleport": "Go.", "flee": "x" * 200},
		"trade": {"sell_price": "`mana`"},
	}
	errors = check_pack(bad, base_pack())
	assert any("'teleport' is not one of" in e for e in errors)
	assert any("'flee' must be 1-160" in e for e in errors)
	assert any("`mana` is not a field" in e for e in errors)


def test_optimizer_reply_edits_only_the_requested_part():
	reply = extract_pack(
		'<pack>{"instructions": "new", "hints": {"flee": "Run."}, "trade": {}}</pack>'
	)

	merged = merge_part(base_pack(), reply, "hints")

	assert merged == {**base_pack(), "hints": {"flee": "Run."}}
	assert merge_part(base_pack(), {"hints": "not a dict"}, "hints") is None
	assert extract_pack("<pack>not json</pack>") is None


def test_score_weights_completion_over_progress():
	assert score([]) == 0.0
	assert score([{"agents": 4, "completed": 4, "progress": 1.0}]) == 100.0
	assert score([{"agents": 4, "completed": 0, "progress": 0.5}]) == 15.0


def _entry(id_, score_, **kw):
	return {"id": id_, "score": score_, "deaths": 0, "calls": 10, "instructions": "x", **kw}


def test_meta_prompt_hides_controls_and_lists_lowest_first():
	history = [_entry("a", 40.0), _entry("b", 10.0), _entry("c", 99.0, control=True)]

	text = meta_prompt(history, "none", "be shorter", part="trade")

	assert text.index("score=10.0") < text.index("score=40.0")
	assert "score=99.0" not in text
	assert 'Change only the "trade" part' in text


def test_supervisor_answer_is_clamped_and_filtered():
	reply = json.dumps(
		{
			"verdict": "adjust",
			"notes": "noisy",
			"set": {"margin": 99, "children": 0, "seeds": 9},
			"focus": "hints",
			"revert_to": "g1c0",
		}
	)

	review = parse_review(reply, ["start", "g1c0"])

	assert review["set"] == {"margin": 15.0, "children": 1}
	assert review["focus"] == "hints" and review["revert_to"] == "g1c0"
	assert parse_review("nonsense", [])["verdict"] == "continue"
	assert "revert_to" not in parse_review('{"revert_to": "made-up"}', ["start"])


def test_health_and_strategy_stats():
	history = [
		_entry("start", 50.0, gen=0),
		_entry("g1c0", 60.0, gen=1, parent="start", edit="A"),
		_entry("g1c1", 45.0, gen=1, parent="start", edit="B"),
		_entry("ctrl-g1", 56.0, gen=1, control=True, parent="g1c0"),
	]

	stats = health(history, 1, history[1], {"margin": 4}, rejected=1, budget=100)
	by_edit = {s["strategy"]: s for s in strategy_stats(history)}

	assert stats["noise"] == 4.0 and stats["jev_calls_used"] == 40
	assert by_edit["A"]["better"] == 1 and by_edit["B"]["mean_change"] == -5.0


def test_meta_answer_is_validated():
	good = json.dumps({"strategies": ["Fix deaths.", "Shorten."], "guidance": "Hints help."})
	assert parse_meta(good) == (["Fix deaths.", "Shorten."], "Hints help.", [])
	assert parse_meta('{"strategies": ["only one"]}')[2]
	assert parse_meta(good, banned=["Hints help"])[2]
