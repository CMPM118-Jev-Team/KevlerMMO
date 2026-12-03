"""Personality enrichers add a personality section in instruction or roleplay style."""

from pathlib import Path

from llm_harness_fixtures import make_snapshot

from llm_harness.plans import plans
from llm_harness.prompts import PromptStrategy, build
from llm_harness.prompts.personalities import (
	Personalities,
	Personality,
	PersonalityEnricher,
	PersonalityStyle,
	make_enricher,
)
from llm_harness.prompts.questions import PlanQuestionBuilder
from llm_harness.prompts.renderers import JsonStateRenderer

CONFIG = Path(__file__).resolve().parents[2] / "config" / "personalities.json"

CAUTIOUS = Personality(
	"cautious",
	instruction="Risk-averse; prefers slow sure outcomes.",
	roleplay="You are a survivor who has seen reckless companions fall; you refuse to die for a shortcut.",
)
AGGRESSIVE = Personality(
	"aggressive",
	instruction="Bold and confrontational; acts first.",
	roleplay="You are the spark before the fire; hesitation is for people who have never been in a real fight.",
)
COLLECTION = Personalities(
	{
		"cautious": {"instruction": CAUTIOUS.instruction, "roleplay": CAUTIOUS.roleplay},
		"aggressive": {"instruction": AGGRESSIVE.instruction, "roleplay": AGGRESSIVE.roleplay},
	}
)
FILE_COLLECTION = Personalities.from_file(CONFIG)


def test_instruction_enricher_adds_personality_section():
	snapshot = make_snapshot()
	enricher = PersonalityEnricher(CAUTIOUS, PersonalityStyle.instruction)
	strategy = PromptStrategy(
		"instruction", JsonStateRenderer(), {"plan": PlanQuestionBuilder()}, (enricher,)
	)

	bundle = build(snapshot, plans(snapshot), strategy=strategy)

	assert "personality" in bundle.state
	block = bundle.state["personality"]
	assert block["style"] == "instruction"
	assert block["name"] == "cautious"
	assert block["rules"] == CAUTIOUS.instruction


def test_roleplay_enricher_adds_character_section():
	snapshot = make_snapshot()
	enricher = PersonalityEnricher(CAUTIOUS, PersonalityStyle.roleplay)
	strategy = PromptStrategy(
		"roleplay", JsonStateRenderer(), {"plan": PlanQuestionBuilder()}, (enricher,)
	)

	bundle = build(snapshot, plans(snapshot), strategy=strategy)

	assert "character" in bundle.state
	block = bundle.state["character"]
	assert block["style"] == "roleplay"
	assert block["name"] == "cautious"
	assert block["character"] == CAUTIOUS.roleplay


def test_each_style_uses_its_own_description():
	snapshot = make_snapshot()

	instruction = build(
		snapshot,
		plans(snapshot),
		strategy=PromptStrategy(
			"ins",
			JsonStateRenderer(),
			{"plan": PlanQuestionBuilder()},
			(PersonalityEnricher(AGGRESSIVE, PersonalityStyle.instruction),),
		),
	)
	roleplay = build(
		snapshot,
		plans(snapshot),
		strategy=PromptStrategy(
			"rp",
			JsonStateRenderer(),
			{"plan": PlanQuestionBuilder()},
			(PersonalityEnricher(AGGRESSIVE, PersonalityStyle.roleplay),),
		),
	)

	assert instruction.state["personality"]["name"] == "aggressive"
	assert roleplay.state["character"]["name"] == "aggressive"
	assert instruction.state["personality"]["rules"] == AGGRESSIVE.instruction
	assert roleplay.state["character"]["character"] == AGGRESSIVE.roleplay
	assert AGGRESSIVE.instruction != AGGRESSIVE.roleplay


def test_make_enricher_resolves_from_a_collection():
	enricher = make_enricher(COLLECTION, "cautious", PersonalityStyle.roleplay)

	assert enricher.personality == CAUTIOUS
	assert enricher.style is PersonalityStyle.roleplay


def test_personalities_get_rejects_unknown_name():
	import pytest

	with pytest.raises(KeyError, match="unknown personality"):
		COLLECTION.get("nobody")


def test_personalities_names_lists_all_labels():
	assert COLLECTION.names == ["aggressive", "cautious"]


def test_enricher_does_not_change_questions():
	snapshot = make_snapshot()
	enricher = PersonalityEnricher(CAUTIOUS)
	strategy = PromptStrategy(
		"with-p", JsonStateRenderer(), {"plan": PlanQuestionBuilder()}, (enricher,)
	)

	bundle = build(snapshot, plans(snapshot), strategy=strategy)

	assert "personality" not in bundle.questions["plan"]["criteria"]


def test_personalities_json_loads_all_seven():
	assert FILE_COLLECTION.names == [
		"aggressive",
		"altruist",
		"cautious",
		"farmer",
		"greedy",
		"loner",
		"researcher",
	]


def test_file_personalities_each_produce_instruction_block():
	snapshot = make_snapshot()
	for name in FILE_COLLECTION.names:
		enricher = make_enricher(FILE_COLLECTION, name, PersonalityStyle.instruction)
		strategy = PromptStrategy(
			name, JsonStateRenderer(), {"plan": PlanQuestionBuilder()}, (enricher,)
		)

		bundle = build(snapshot, plans(snapshot), strategy=strategy)

		assert "personality" in bundle.state, name
		block = bundle.state["personality"]
		assert block["style"] == "instruction", name
		assert block["name"] == name, name
		assert block["rules"] == FILE_COLLECTION.get(name).instruction, name


def test_file_personalities_each_produce_roleplay_block():
	snapshot = make_snapshot()
	for name in FILE_COLLECTION.names:
		enricher = make_enricher(FILE_COLLECTION, name, PersonalityStyle.roleplay)
		strategy = PromptStrategy(
			name, JsonStateRenderer(), {"plan": PlanQuestionBuilder()}, (enricher,)
		)

		bundle = build(snapshot, plans(snapshot), strategy=strategy)

		assert "character" in bundle.state, name
		block = bundle.state["character"]
		assert block["style"] == "roleplay", name
		assert block["name"] == name, name
		assert block["character"] == FILE_COLLECTION.get(name).roleplay, name


def test_policy_wires_enrichers_into_prompt_strategy():
	from llm_harness.policy import SystemOnePolicy

	enricher = PersonalityEnricher(CAUTIOUS, PersonalityStyle.instruction)
	policy = SystemOnePolicy(enrichers=(enricher,))

	assert enricher in policy.prompt_strategy.enrichers
	assert len(policy.prompt_strategy.enrichers) == 1


def test_policy_without_enrichers_keeps_default_strategy():
	from llm_harness.policy import SystemOnePolicy

	policy = SystemOnePolicy()
	assert policy.prompt_strategy.enrichers == ()
