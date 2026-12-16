"""Every task in the training curriculum and the held-out set reads as a sentence."""

import pytest

from llm_harness.task_text import EVENTS, KINDS, describe_task


class Hat: ...


class Potion: ...


class Range: ...


class Foilage: ...


@pytest.mark.parametrize(
	("kind", "kwargs", "sentence"),
	[
		(
			"EquipItem",
			{"item": Hat, "level": 3, "num_agent": 1},
			"Equip a hat of level 3 or higher.",
		),
		("CountEvent", {"event": "EAT_FOOD", "N": 3}, "Eat food 3 times."),
		("CountEvent", {"event": "GIVE_GOLD", "N": 1}, "Give gold to another agent once."),
		(
			"ConsumeItem",
			{"item": Potion, "level": 1, "quantity": 2},
			"Drink 2 potions of level 1 or higher in total.",
		),
		(
			"FullyArmed",
			{"combat_style": Range, "level": 1, "num_agent": 1},
			"Have a hat, a top, a bottom, a bow and arrows of level 1 or higher equipped at once.",
		),
		("CanSeeTile", {"tile_type": Foilage}, "Get close enough to see a foliage tile."),
		("ScoreHit", {"combat_style": Range, "N": 1}, "Land 1 hit with range attacks."),
		("TickGE", {"num_tick": 1024}, "Stay alive until tick 1024."),
		("TickGE", {}, "Stay alive until the end of the game."),
		("Unknown", {"item": Hat}, "Complete the task Unknown (item hat)."),
	],
)
def test_pinned_sentences(kind, kwargs, sentence):
	assert describe_task(kind, kwargs) == sentence


@pytest.mark.parametrize(
	"path",
	[
		"curriculum_generation/curriculum_with_embedding.pkl",
		"neurips23_evaluation/heldout_task_with_embedding.pkl",
	],
)
def test_every_task_in_the_task_files_has_a_sentence(path):
	pytest.importorskip("nmmo")
	dill = pytest.importorskip("dill")
	from llm_harness.env import REPO_ROOT

	with open(REPO_ROOT / path, "rb") as f:
		specs = dill.load(f)
	for spec in specs:
		kind, kwargs = spec.eval_fn.__name__, spec.eval_fn_kwargs
		assert kind in KINDS, kind
		assert kind != "CountEvent" or kwargs["event"] in EVENTS, kwargs
		sentence = describe_task(kind, kwargs)
		assert sentence.endswith(".") and "<" not in sentence and "_" not in sentence, sentence
