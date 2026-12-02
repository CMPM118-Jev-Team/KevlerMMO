import pytest
from llm_harness_fixtures import make_snapshot, make_tiles

from llm_harness.constants import WATER
from llm_harness.perception import DIRECTIONS, Item, Option
from llm_harness.policy import SystemOnePolicy
from llm_harness.systemone import Response

MOVES = tuple(Option(f"move:{d}", "Move", {"Direction": i}) for i, d in enumerate(DIRECTIONS))
STAY = {"Move": {"Direction": 4}}


class StubClient:
	"""Answers the plan question with the given choices in turn, the last one repeated."""

	def __init__(self, *choices: str) -> None:
		self.choices = list(choices)
		self.states: list[dict] = []
		self.questions: list[dict] = []

	@property
	def calls(self) -> int:
		return len(self.states)

	def system_one(self, state, questions):
		self.states.append(state)
		self.questions.append(questions)
		choice = self.choices[min(self.calls - 1, len(self.choices) - 1)]
		return Response(model="stub", answers={"plan": {"choice": choice, "confidence": 0.8}})


def view(tick: int, health: int = 100, water=(0, -3), **overrides):
	"""Open grass with one water tile, every move legal, nothing else around."""
	values = {
		"tick": tick,
		"health": health,
		"entities": (),
		"inventory": (),
		"options": MOVES,
		"tiles": make_tiles({water: WATER} if water else {}),
	}
	values.update(overrides)
	return make_snapshot(**values)


def test_asks_once_then_follows_the_plan_without_asking():
	client = StubClient("drink")
	policy = SystemOnePolicy(client)

	first = policy.act(view(10))
	assert (first.source, first.plan_id, first.option_id) == ("model", "drink", "move:west")
	assert first.trigger == "you have no plan"
	assert client.states[0]["plan"] == {"asked_because": "you have no plan", "current": None}

	second = policy.act(view(11))
	assert (second.source, second.plan_id, second.trigger) == ("plan", "drink", None)
	assert client.calls == 1


def test_a_hungry_agent_is_offered_its_ration_but_never_eats_on_its_own():
	client = StubClient("stay")
	ration = Item(0, 16, 1, 2, False)
	snapshot = view(
		10,
		food=5,
		inventory=(ration,),
		options=(*MOVES, Option("use:0", "Use", {"InventoryItem": 0})),
	)

	decision = SystemOnePolicy(client).act(snapshot)

	assert decision.action == STAY
	assert client.questions[0]["plan"]["criteria"]["use:0"] == "Eat the ration level 1"


def test_asks_again_when_the_plan_finishes_or_becomes_impossible():
	client = StubClient("drink")
	policy = SystemOnePolicy(client)
	done = policy.act(view(10, water=(0, -1)))  # already beside the water
	assert done.action == STAY and done.plan_id == "drink"
	assert policy.act(view(11, water=(0, -1))).trigger == "your plan finished"

	policy.act(view(12))
	assert policy.act(view(13, water=None)).trigger == "your plan is no longer possible"


def test_damage_interrupts_the_plan_at_most_once_per_cooldown():
	client = StubClient("drink")
	policy = SystemOnePolicy(client)
	policy.act(view(10, health=100))

	assert policy.act(view(11, health=90)).trigger == "you took 10 damage"
	assert policy.act(view(12, health=80)).source == "plan"  # within the cooldown
	assert policy.act(view(14, health=70)).trigger == "you took 10 damage"
	assert client.calls == 3


def test_the_same_plan_is_questioned_after_the_interval():
	client = StubClient("drink")
	policy = SystemOnePolicy(client, interval=3)
	policy.act(view(10))

	assert [policy.act(view(t)).source for t in (11, 12)] == ["plan", "plan"]
	assert policy.act(view(13)).trigger == "you have followed this plan for 3 ticks"
	assert client.states[-1]["plan"]["current"] == "Drink at water: 2 steps, offset (+0,-2)"


def test_waiting_holds_still_until_something_changes():
	client = StubClient("stay")
	policy = SystemOnePolicy(client)
	policy.act(view(10))

	follow = policy.act(view(11))
	assert (follow.source, follow.action) == ("plan", STAY)
	assert client.calls == 1


def test_an_answer_that_is_not_a_plan_is_logged_and_asked_again():
	client = StubClient("fly", "drink")
	policy = SystemOnePolicy(client)

	bad = policy.act(view(10))
	assert bad.action == STAY and "not one of the offered plans" in bad.error
	assert policy.act(view(11)).trigger == "your last answer was not one of the plans"


def test_nothing_to_choose_is_idle_and_sends_nothing():
	client = StubClient("drink")

	decision = SystemOnePolicy(client).act(view(10, water=None, options=()))

	assert decision.source == "idle"
	assert decision.action == {}
	assert client.calls == 0


def test_a_model_client_is_required_when_plans_exist():
	with pytest.raises(RuntimeError, match="needs a client"):
		SystemOnePolicy().act(view(10))
