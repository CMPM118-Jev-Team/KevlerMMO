"""The full-json strategy must be today's state and question, minus ``legal`` for plans."""

import pytest
from llm_harness_fixtures import make_snapshot

from llm_harness.perception import to_state
from llm_harness.plans import plan_questions, plans
from llm_harness.prompts import PromptStrategy, build, build_variants, get
from llm_harness.prompts.questions import PlanQuestionBuilder
from llm_harness.prompts.renderers import JsonStateRenderer


def test_full_json_reproduces_the_current_prompt():
	snapshot = make_snapshot()
	menu = plans(snapshot)

	bundle = build(snapshot, menu, trigger="debug", current_plan_desc="old plan")
	expected_state = to_state(snapshot)
	del expected_state["legal"]  # repeats the plan menu
	expected_state["plan"] = {"asked_because": "debug", "current": "old plan"}

	assert bundle.name == "full-json"
	assert bundle.state == expected_state
	assert bundle.questions == plan_questions(menu)
	assert bundle.token_estimate is not None


def test_direct_control_keeps_the_legal_menu_its_questions_point_at():
	snapshot = make_snapshot()

	bundle = build(snapshot, snapshot.options, kind="action")

	assert bundle.state["legal"] == to_state(snapshot)["legal"]


def test_plan_build_does_not_mutate_the_context_facts():
	class Capture:
		context = None

		def enrich(self, context, snapshot):
			self.context = context

	capture = Capture()
	strategy = PromptStrategy(
		"capture",
		JsonStateRenderer(),
		{"plan": PlanQuestionBuilder()},
		(capture,),
	)
	snapshot = make_snapshot()
	bundle = strategy.build(snapshot, plans(snapshot))

	assert "legal" in capture.context.facts
	assert "legal" not in bundle.state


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
