"""The representative panel and scoring stay faithful to the official categories."""

import pytest

from llm_harness.benchmark import (
	CATEGORIES,
	CATEGORY_WEIGHT,
	PANEL_AGENTS,
	category_for,
	select_panel,
	summarize,
)


def test_panel_is_fixed_32_agents_and_covers_every_category():
	names = (
		["Task_TickGE_(num_tick:1024)"]
		+ [f"Task_DefeatEntity_(npc:{i})" for i in range(3)]
		+ [f"Task_OccupyTile_(tile:{i})" for i in range(2)]
		+ [f"Task_AttainSkill_(skill:Melee_level:{i})" for i in range(8)]
		+ [f"Task_HarvestItem_(item:i{i})" for i in range(16)]
		+ [f"Task_EarnGold_(amount:{i})" for i in range(5)]
	)
	first = select_panel(names, seed=1)
	assert first == select_panel(names, seed=1)
	assert len(first) == 32 == sum(PANEL_AGENTS.values())
	for category in CATEGORIES:
		indices = [index for name, index in first if name == category]
		assert len(indices) == PANEL_AGENTS[category]
		if category != "survival":
			assert len(set(indices)) == len(indices)


@pytest.mark.parametrize(
	("task_name", "category"),
	[
		("Task_TickGE_(num_tick:1024)_reward_to:agent", "survival"),
		("Task_CountEvent_(event:PLAYER_KILL_N:20)_reward_to:agent", "combat"),
		("Task_DefeatEntity_(agent_type:npc_level:1_num_agent:20)_reward_to:agent", "combat"),
		("Task_CountEvent_(event:GO_FARTHEST_N:64)_reward_to:agent", "exploration"),
		("Task_OccupyTile_(row:80_col:80)_reward_to:agent", "exploration"),
		("Task_AttainSkill_(skill:Melee_level:10_num_agent:1)_reward_to:agent", "skill"),
		("Task_HarvestItem_(item:Whetstone_level:1_quantity:20)_reward_to:agent", "item"),
		("Task_ConsumeItem_(item:Ration_level:1_quantity:20)_reward_to:agent", "item"),
		("Task_EquipItem_(item:Hat_level:1_num_agent:1)_reward_to:agent", "item"),
		("Task_FullyArmed_(combat_style:Melee_level:1_num_agent:1)_reward_to:agent", "item"),
		("Task_CountEvent_(event:EARN_GOLD_N:20)_reward_to:agent", "market"),
		("Task_CountEvent_(event:BUY_ITEM_N:20)_reward_to:agent", "market"),
		("Task_EarnGold_(amount:100)_reward_to:agent", "market"),
		("Task_HoardGold_(amount:100)_reward_to:agent", "market"),
		("Task_MakeProfit_(amount:100)_reward_to:agent", "market"),
	],
)
def test_category_for_covers_every_official_task_key(task_name, category):
	assert category_for(task_name) == category


def test_category_for_rejects_unknown_task_names():
	with pytest.raises(ValueError, match="no benchmark category"):
		category_for("Task_Unknown_(x:1)")


def test_select_panel_rejects_an_empty_category_pool():
	with pytest.raises(ValueError, match="no tasks for benchmark category: combat"):
		select_panel(["Task_TickGE_(num_tick:1024)"])


def test_select_panel_rejects_unknown_count_categories():
	with pytest.raises(ValueError, match="unknown benchmark categories"):
		select_panel(["Task_TickGE_(num_tick:1024)"], counts={"survival": 1, "bogus": 1})


def test_weighted_score_keeps_six_equal_categories_and_a_100_ceiling():
	rows = [
		{"category": category, "progress": 1.0, "completed": True}
		for category in CATEGORIES
		for _ in range(PANEL_AGENTS[category])
	]
	summary = summarize(rows)
	assert summary["weighted_score"] == pytest.approx(6 * CATEGORY_WEIGHT)
	assert summary["mean_progress"] == 1.0
	assert summary["completed"] == 1.0
	assert set(summary["categories"]) == set(CATEGORIES)


def test_weighted_score_weights_categories_equally_not_agents():
	# Survival has 2 of 32 agents; a row-average would score this 6.25.
	rows = [
		{"category": "survival", "progress": 1.0, "completed": True},
		{"category": "survival", "progress": 1.0, "completed": True},
		*[
			{"category": category, "progress": 0.0, "completed": False}
			for category in CATEGORIES
			if category != "survival"
			for _ in range(PANEL_AGENTS[category])
		],
	]
	summary = summarize(rows)
	assert summary["weighted_score"] == pytest.approx(CATEGORY_WEIGHT)
	assert summary["mean_progress"] == pytest.approx(2 / 32)
	assert summary["completed"] == pytest.approx(2 / 32)
	assert summary["categories"]["survival"]["agents"] == 2
	assert summary["categories"]["combat"]["agents"] == 3


def test_summarize_handles_empty_rows_and_missing_categories():
	summary = summarize([])
	assert summary["weighted_score"] == 0.0
	assert summary["mean_progress"] == 0.0
	assert summary["completed"] == 0.0
	assert set(summary["categories"]) == set(CATEGORIES)
	assert all(item["agents"] == 0 for item in summary["categories"].values())


def test_summarize_rejects_unknown_categories():
	with pytest.raises(ValueError, match="unknown benchmark category"):
		summarize([{"category": "bogus", "progress": 0.0}])
