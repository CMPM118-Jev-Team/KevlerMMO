"""Every task in the training curriculum and the held-out set reads as a sentence."""

import pytest

from llm_harness.task_text import EVENTS, KINDS, describe_task


class Hat: ...


class Potion: ...


class Range: ...


class Foilage: ...


class Ore: ...


class Grass: ...


class Bard: ...


class Taming: ...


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
			"DefeatEntity",
			{"agent_type": "npc", "level": 3, "num_agent": 1},
			"Defeat 1 NPC of level 3 or higher.",
		),
		(
			"DefeatEntity",
			{"agent_type": "player", "level": 1, "num_agent": 2},
			"Defeat 2 other agents of level 1 or higher.",
		),
		(
			"FullyArmed",
			{"combat_style": Range, "level": 1, "num_agent": 1},
			"Have a hat, a top, a bottom, a bow and an arrow of level 1 or higher "
			"equipped at once.",
		),
		(
			"FullyArmed",
			{"combat_style": Bard, "level": 1, "num_agent": 1},
			"Have a hat, a top, a bottom, a bard weapon and ammunition of level 1 "
			"or higher equipped at once.",
		),
		("CanSeeTile", {"tile_type": Foilage}, "Get close enough to see a foliage tile."),
		("CanSeeTile", {"tile_type": Ore}, "Get close enough to see an ore tile."),
		("CanSeeTile", {"tile_type": Grass}, "Get close enough to see a grass tile."),
		(
			"PracticeSkillWithTool",
			{"skill": Taming, "exp": 10},
			"Equip a taming tool and gain 10 experience in the taming skill.",
		),
		("ScoreHit", {"combat_style": Range, "N": 1}, "Land 1 hit with range attacks."),
		("TickGE", {"num_tick": 1024}, "Stay alive until tick 1024."),
		("TickGE", {}, "Stay alive until the end of the game."),
		("Unknown", {"item": Hat}, "Complete the task Unknown (item hat)."),
	],
)
def test_pinned_sentences(kind, kwargs, sentence):
	assert describe_task(kind, kwargs) == sentence


def test_targets_translated_by_make_task_from_spec_read_as_agents():
	pytest.importorskip("nmmo")
	from nmmo.task import base_predicates as bp
	from nmmo.task.task_spec import TaskSpec, make_task_from_spec

	from llm_harness.adapter import task_kind

	teams = {0: [1], 1: [2, 3]}
	group = TaskSpec(eval_fn=bp.CanSeeGroup, eval_fn_kwargs={"target": "left_team"})
	group_task = make_task_from_spec(teams, [group])[0]
	assert describe_task(*task_kind(group_task)) == "Get close enough to see one of agents 2, 3."

	leader = TaskSpec(eval_fn=bp.CanSeeAgent, eval_fn_kwargs={"target": "right_team_leader"})
	leader_task = make_task_from_spec(teams, [leader])[0]
	assert describe_task(*task_kind(leader_task)) == "Get close enough to see agent 2."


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
