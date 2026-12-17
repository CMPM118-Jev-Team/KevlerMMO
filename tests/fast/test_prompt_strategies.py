"""The full-json strategy must be byte-for-byte today's state and question."""

import pytest
from llm_harness_fixtures import make_snapshot

from llm_harness.perception import to_state
from llm_harness.plans import PLAN_QUESTION, plan_question, plans
from llm_harness.prompts import PromptStrategy, build, build_variants, get
from llm_harness.prompts.questions import PlanQuestionBuilder
from llm_harness.prompts.renderers import JsonStateRenderer


def test_full_json_reproduces_the_current_prompt():
	snapshot = make_snapshot()
	menu = plans(snapshot)

	bundle = build(snapshot, menu, trigger="debug", current_plan_desc="old plan")
	expected_state = to_state(snapshot)
	expected_state["plan"] = {"asked_because": "debug", "current": "old plan"}

	assert bundle.name == "full-json"
	assert bundle.state == expected_state
	assert bundle.questions == {PLAN_QUESTION: plan_question(menu)}
	assert bundle.token_estimate is not None


def test_trigger_is_not_added_when_absent():
	snapshot = make_snapshot()

	assert "plan" not in build(snapshot, plans(snapshot)).state


def test_unknown_strategy_names_fail_loudly():
	with pytest.raises(KeyError, match="unknown prompt strategy"):
		build(make_snapshot(), plans(make_snapshot()), strategy="nope")


def test_variants_come_from_the_same_facts():
	snapshot = make_snapshot()
	menu = plans(snapshot)
	strategies = [
		PromptStrategy("one", JsonStateRenderer(), {"plan": PlanQuestionBuilder()}),
		PromptStrategy("two", JsonStateRenderer(), {"plan": PlanQuestionBuilder()}),
	]

	variants = build_variants(snapshot, menu, strategies)

	assert set(variants) == {"one", "two"}
	assert variants["one"].state == variants["two"].state
	assert variants["one"].questions == variants["two"].questions


def test_get_accepts_a_name_or_a_strategy():
	strategy = PromptStrategy("inline", JsonStateRenderer(), {"plan": PlanQuestionBuilder()})

	assert get("full-json").name == "full-json"
	assert get(strategy) is strategy


def test_vision_map_changes_only_the_map():
	from llm_harness.vision import IMAGE_KEY, IMAGE_LEGEND

	snapshot = make_snapshot()
	menu = plans(snapshot)
	text = build(snapshot, menu, trigger="debug")
	vision = build(snapshot, menu, strategy="vision-map", trigger="debug")

	assert vision.state["map"] == {"radius": 7, "image": "attached", "legend": IMAGE_LEGEND}
	assert vision.state[IMAGE_KEY].startswith("data:image/png;base64,")
	rest = {k: v for k, v in vision.state.items() if k not in ("map", IMAGE_KEY)}
	assert rest == {k: v for k, v in text.state.items() if k != "map"}
	assert vision.questions == text.questions
	assert {"dr", "dc"} <= set(vision.state["entities"][0])


def test_vision_map_estimate_prices_the_image_not_its_base64():
	from llm_harness.prompts.token_budget import estimate_tokens
	from llm_harness.vision import IMAGE_KEY, IMAGE_TOKEN_ESTIMATE

	snapshot = make_snapshot()
	bundle = build(snapshot, plans(snapshot), strategy="vision-map")
	text_state = {k: v for k, v in bundle.state.items() if k != IMAGE_KEY}

	expected = estimate_tokens(text_state, bundle.questions) + IMAGE_TOKEN_ESTIMATE
	assert bundle.token_estimate == expected


def test_vision_map_serves_direct_control_too():
	from llm_harness.decisions import preview_request

	snapshot = make_snapshot()
	request = preview_request(snapshot, "direct")
	bundle = build(snapshot, request.menu, strategy="vision-map", kind=request.kind)
	assert bundle.questions
