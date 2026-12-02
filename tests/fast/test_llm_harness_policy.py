import pytest
from llm_harness_fixtures import make_snapshot

from llm_harness.perception import Item, Option
from llm_harness.policy import SystemOnePolicy
from llm_harness.systemone import Response

MOVE_MENU = (
	Option("move:north", "Move", {"Direction": 0}),
	Option("move:south", "Move", {"Direction": 1}),
	Option("move:east", "Move", {"Direction": 2}),
	Option("move:west", "Move", {"Direction": 3}),
	Option("move:stay", "Move", {"Direction": 4}),
)


class StubClient:
	def __init__(self, answers) -> None:
		self.answers = answers
		self.calls = 0

	def system_one(self, state, questions):
		self.calls += 1
		return Response(model="stub", answers=self.answers)


def hungry(**overrides):
	values = {
		"food": 10,
		"inventory": (Item(0, 16, 1, 2, False),),
		"options": (Option("use:0", "Use", {"InventoryItem": 0}), *MOVE_MENU),
	}
	values.update(overrides)
	return make_snapshot(**values)


def test_a_hungry_agent_with_a_ration_still_asks_the_model():
	client = StubClient({"action": {"choice": "stay"}})
	snapshot = hungry(health=20, water=10)

	decision = SystemOnePolicy(client).act(snapshot)

	assert decision.source == "model"
	assert decision.action == {"Move": {"Direction": 4}}
	assert client.calls == 1


def test_model_is_asked_every_tick():
	client = StubClient({"action": {"choice": "stay"}})
	policy = SystemOnePolicy(client)

	decision = policy.act(make_snapshot())

	assert decision.source == "model"
	assert decision.action == {"Move": {"Direction": 4}}
	assert decision.option_id == "move:stay"
	assert decision.confidence is None
	assert decision.response is not None
	assert client.calls == 1


def test_no_questions_means_idle():
	client = StubClient({"action": {"choice": "stay"}})
	policy = SystemOnePolicy(client)

	decision = policy.act(make_snapshot(options=()))

	assert decision.source == "idle"
	assert decision.action == {}
	assert client.calls == 0


def test_a_model_client_is_required_when_questions_exist():
	with pytest.raises(RuntimeError, match="needs a client"):
		SystemOnePolicy().act(make_snapshot())
