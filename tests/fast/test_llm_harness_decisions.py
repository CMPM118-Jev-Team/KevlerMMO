"""Decision strategies are swappable, and prompt strategies stay in charge of wording."""

from dataclasses import replace

import pytest
from llm_harness_fixtures import make_snapshot

from llm_harness.actions import fallback
from llm_harness.decisions import DecisionRequest, get, preview_request
from llm_harness.perception import Snapshot
from llm_harness.plans import PLAN_QUESTION, plans
from llm_harness.policy import Decision, SystemOnePolicy
from llm_harness.prompts import ActionQuestionBuilder, PromptContext, PromptStrategy
from llm_harness.prompts.questions import PlanQuestionBuilder
from llm_harness.prompts.renderers import JsonStateRenderer
from llm_harness.systemone import Response


class StubClient:
	"""Answers the named questions with fixed choices and records each request."""

	def __init__(self, answers: dict[str, str]) -> None:
		self.answers = answers
		self.calls: list[dict] = []

	def system_one(self, state: dict, questions: dict[str, dict]) -> Response:
		self.calls.append(questions)
		answers = {
			name: {"choice": choice, "confidence": 0.8} for name, choice in self.answers.items()
		}
		return Response(model="stub", answers=answers)


def test_plan_and_direct_are_registered():
	assert get("plan").name == "plan"
	assert get("plan").question_kind == "plan"
	assert get("direct").question_kind == "action"


def test_unknown_decision_strategy_fails_loudly():
	with pytest.raises(KeyError, match="unknown decision strategy"):
		SystemOnePolicy(StubClient({}), decision_strategy="nope")


def test_plan_asks_only_when_needed():
	snapshot = make_snapshot()
	choice = plans(snapshot)[0].plan_id
	client = StubClient({PLAN_QUESTION: choice})
	policy = SystemOnePolicy(client)

	decision = policy.act(snapshot)
	assert decision.decision_strategy == "plan"
	assert decision.bundle is not None
	assert decision.bundle.name == "full-json"
	assert len(client.calls) == 1

	policy.act(replace(snapshot, tick=snapshot.tick + 1))
	assert len(client.calls) == 1  # still following the plan, no second request


def test_direct_asks_every_tick_and_composes_a_legal_action():
	snapshot = make_snapshot()
	client = StubClient({"action": "move", "move_direction": "stay"})
	policy = SystemOnePolicy(client, decision_strategy="direct")

	first = policy.act(snapshot)
	assert first.source == "model"
	assert first.decision_strategy == "direct"
	assert first.action == {"Move": {"Direction": 4}}
	assert first.option_id == "move:stay"
	assert first.bundle is not None
	assert first.bundle.name == "full-json"
	assert "action" in first.questions

	policy.act(replace(snapshot, tick=snapshot.tick + 1))
	assert len(client.calls) == 2


def test_a_fake_decision_strategy_can_be_swapped_in():
	class Marker:
		name = "marker"
		question_kind = "plan"

		def new_state(self) -> dict:
			return {"asks": 0}

		def request(self, snapshot: Snapshot, state: dict, **kwargs) -> DecisionRequest:
			state["asks"] += 1
			return DecisionRequest("plan", plans(snapshot), "fake trigger")

		def follow(self, snapshot: Snapshot, state: dict, *, source: str = "plan") -> Decision:
			action = fallback(snapshot.options)
			return Decision(action, source)

		def resolve(self, snapshot, state, request, response, questions) -> Decision:
			action = fallback(snapshot.options)
			return Decision(action, "model", confidence=1.0)

	client = StubClient({PLAN_QUESTION: "anything"})
	decision = SystemOnePolicy(client, decision_strategy=Marker()).act(make_snapshot())

	assert decision.decision_strategy == "marker"
	assert decision.trigger == "fake trigger"
	assert decision.bundle is not None
	assert client.calls[0] == decision.questions


def test_prompt_strategy_must_support_the_decision_kind():
	prompt = PromptStrategy("plan-only", JsonStateRenderer(), {"plan": PlanQuestionBuilder()})

	with pytest.raises(ValueError, match="no question builder for 'action'"):
		SystemOnePolicy(StubClient({}), prompt_strategy=prompt, decision_strategy="direct")


def test_direct_composes_with_a_custom_prompt_builder():
	class TaggedAction:
		def build(self, menu, context: PromptContext, snapshot=None) -> dict[str, dict]:
			questions = ActionQuestionBuilder().build(menu, context, snapshot)
			questions["action"]["instructions"] = (
				"COMPRESSED " + questions["action"]["instructions"]
			)
			return questions

	prompt = PromptStrategy(
		"compressed",
		JsonStateRenderer(),
		{"plan": PlanQuestionBuilder(), "action": TaggedAction()},
	)
	client = StubClient({"action": "move", "move_direction": "stay"})
	decision = SystemOnePolicy(client, prompt_strategy=prompt, decision_strategy="direct").act(
		make_snapshot()
	)

	assert decision.questions["action"]["instructions"].startswith("COMPRESSED")
	assert decision.action == {"Move": {"Direction": 4}}
	assert decision.bundle is not None
	assert decision.bundle.name == "compressed"


def test_preview_request_uses_the_selected_decision_kind():
	snapshot = make_snapshot()

	assert preview_request(snapshot, "plan").kind == "plan"
	assert preview_request(snapshot, "direct").kind == "action"
