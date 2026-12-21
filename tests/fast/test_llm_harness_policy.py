import pytest
from llm_harness_fixtures import MOVES, make_tiles, quiet

from llm_harness.actions import STAY
from llm_harness.constants import WATER
from llm_harness.perception import Item, Option
from llm_harness.policy import SystemOnePolicy
from llm_harness.prompts import PromptContext, PromptStrategy
from llm_harness.prompts.questions import PlanQuestionBuilder
from llm_harness.prompts.renderers import JsonStateRenderer
from llm_harness.systemone import Response


class StubClient:
	"""Answers with the given choices in turn, the last one repeated. A choice is the plan
	answer, or a dict of answers by question name for trades and their follow-ups."""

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
		picks = choice if isinstance(choice, dict) else {"plan": choice}
		answers = {name: {"choice": pick, "confidence": 0.8} for name, pick in picks.items()}
		return Response(model="stub", answers=answers)


def view(tick: int, health: int = 100, water=(0, -3), **overrides):
	"""Open grass with one water tile, every move legal, nothing else around."""
	tiles = make_tiles({water: WATER} if water else {})
	return quiet(**{"tick": tick, "health": health, "tiles": tiles, **overrides})


def test_asks_once_then_follows_the_plan_without_asking():
	client = StubClient("drink")
	policy = SystemOnePolicy(client)

	first = policy.act(view(10))
	assert (first.source, first.plan_id, first.option_id) == ("model", "drink", "move:west")
	assert first.trigger == "you have no plan"
	assert client.states[0]["plan"] == {"asked_because": "you have no plan", "current": None}
	assert first.bundle is not None
	assert first.bundle.name == "full-json"
	assert first.bundle.state == client.states[0]
	assert first.bundle.questions == client.questions[0]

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
	criteria = client.questions[0]["plan"]["criteria"]
	assert criteria["use:0"] == "Eat the ration level 1: +55 food and +55 water"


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
	assert policy.act(view(17, health=60, food=0)).trigger == "you took 10 damage while out of food"
	assert client.calls == 4


def test_the_same_plan_is_questioned_after_the_interval():
	client = StubClient("drink")
	policy = SystemOnePolicy(client, interval=3)
	policy.act(view(10))

	assert [policy.act(view(t)).source for t in (11, 12)] == ["plan", "plan"]
	assert policy.act(view(13)).trigger == "you have followed this plan for 3 ticks"
	current = "Drink at water, refilling water to 100: 2 steps, offset (+0,-2)"
	assert client.states[-1]["plan"]["current"] == current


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


def test_a_trade_is_picked_by_type_then_by_its_details():
	sells = tuple(
		Option(f"sell:{s}:{g}", "Sell", {"InventoryItem": s, "Price": g - 1})
		for s in (0, 1)
		for g in (10, 50)
	)
	items = (Item(0, 16, 1, 1, False), Item(1, 5, 1, 1, False))
	client = StubClient(
		{"plan": "sell", "sell_item": "1", "sell_price_0": "10", "sell_price_1": "50"},
		{"plan": "sell", "sell_item": "9"},
	)
	policy = SystemOnePolicy(client)

	sold = policy.act(view(10, inventory=items, options=(*MOVES, *sells)))
	assert (sold.option_id, sold.plan_id) == ("sell:1:50", "sell:1:50")
	assert set(client.questions[0]) == {"plan", "sell_item", "sell_price_0", "sell_price_1"}
	bad = policy.act(view(11, inventory=items, options=(*MOVES, *sells)))
	assert bad.action == STAY and "not one of the offered plans" in bad.error


def test_nothing_to_choose_is_idle_and_sends_nothing():
	client = StubClient("drink")

	decision = SystemOnePolicy(client).act(view(10, water=None, options=()))

	assert decision.source == "idle"
	assert decision.action == {}
	assert client.calls == 0


def test_a_model_client_is_required_when_plans_exist():
	with pytest.raises(RuntimeError, match="needs a client"):
		SystemOnePolicy().act(view(10))


def test_a_selected_strategy_enriches_the_bundle():
	class Marker:
		def enrich(self, context: PromptContext, snapshot) -> None:
			context.merge("marker", snapshot.tick)

	strategy = PromptStrategy(
		"marked", JsonStateRenderer(), {"plan": PlanQuestionBuilder()}, (Marker(),)
	)
	decision = SystemOnePolicy(StubClient("drink"), prompt_strategy=strategy).act(view(10))

	assert decision.bundle is not None
	assert decision.bundle.name == "marked"
	assert decision.bundle.state["marker"] == 10
