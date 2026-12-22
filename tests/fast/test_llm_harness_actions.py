import pytest

from llm_harness.actions import (
	action_for,
	build_action,
	fallback,
	option_id_for,
	options_from_masks,
	validate_action,
)
from llm_harness.perception import Option

MENU = (
	Option("move:north", "Move", {"Direction": 0}),
	Option("move:stay", "Move", {"Direction": 4}),
	Option("attack:1:melee", "Attack", {"Style": 0, "Target": 1}),
)


def masks(**overrides):
	base = {
		"Move": {"Direction": [1, 0, 1, 1, 1]},
		"Attack": {"Style": [1, 1, 1], "Target": [0, 1, 1] + [0] * 97 + [1]},
		"Use": {"InventoryItem": [1, 0] + [0] * 10 + [1]},
		"Give": {"InventoryItem": [1, 0] + [0] * 10 + [1], "Target": [0, 1] + [0] * 98 + [1]},
		"Destroy": {"InventoryItem": [0, 1] + [0] * 10 + [1]},
		"Sell": {"InventoryItem": [1, 0] + [0] * 10 + [1], "Price": [1] * 99},
		"Buy": {"MarketItem": [0, 0, 1] + [0] * 381 + [1]},
		"GiveGold": {"Price": [1] * 99, "Target": [0, 1] + [0] * 98 + [1]},
	}
	base.update(overrides)
	return base


def ids(options, head=None):
	return [option.option_id for option in options if head is None or option.head == head]


def test_move_options_skip_blocked_directions():
	assert ids(options_from_masks(masks()), "Move") == [
		"move:north",
		"move:east",
		"move:west",
		"move:stay",
	]


def test_noop_slots_are_never_options():
	option_ids = ids(options_from_masks(masks(), targets=[1]))

	assert "attack:100:melee" not in option_ids
	assert "use:12" not in option_ids
	assert "buy:384" not in option_ids
	assert "give:0:100" not in option_ids
	assert "give_gold:100:1" not in option_ids


def test_attack_options_follow_preferred_target_order():
	option_ids = ids(options_from_masks(masks(), targets=[2, 1], max_targets=1), "Attack")

	assert option_ids == ["attack:2:melee", "attack:2:range", "attack:2:mage"]


def test_attack_options_respect_the_mask():
	assert ids(options_from_masks(masks(), targets=[0]), "Attack") == []


def test_sell_price_id_is_gold():
	prices = (1, 2, 3, 4, 5, 8, 10, 12, 20, 35, 60, 99)
	assert ids(options_from_masks(masks()), "Sell") == [f"sell:0:{gold}" for gold in prices]


def test_the_price_an_item_last_failed_at_is_not_offered():
	two = masks(Sell={"InventoryItem": [1, 1] + [0] * 10 + [1], "Price": [1] * 99})

	def sells(failed):
		return ids(options_from_masks(two, sell_prices=(0, 4, 7), failed_prices=failed), "Sell")

	every = ["sell:0:1", "sell:0:5", "sell:0:8", "sell:1:1", "sell:1:5", "sell:1:8"]
	assert sells({}) == every
	assert sells({0: 8}) == [option for option in every if option != "sell:0:8"]
	assert sells({0: 1}) == every  # 1 gold stays, for tasks that need a listing


def test_a_mask_without_prices_yields_no_price_options():
	no_prices = masks(
		Sell={"InventoryItem": [1, 0] + [0] * 10 + [1]},
		GiveGold={"Target": [0, 1] + [0] * 98 + [1]},
	)

	assert ids(options_from_masks(no_prices), "Sell") == []
	assert ids(options_from_masks(no_prices), "GiveGold") == []


def test_buy_follows_market_order_and_mask():
	assert ids(options_from_masks(masks(), market_rows=[2, 1, 0]), "Buy") == ["buy:2"]


def test_identical_items_are_offered_once():
	# four identical rations would otherwise fill the four sell slots and hide the spear
	slots = [1, 1, 1, 1, 1] + [0] * 7 + [1]
	ration, spear = (16, 1, 1, False), (5, 1, 1, False)
	got = options_from_masks(
		masks(
			Sell={"InventoryItem": slots, "Price": [1] * 99},
			Destroy={"InventoryItem": [0, *slots[1:]]},
		),
		item_kinds={0: ration, 1: ration, 2: ration, 3: ration, 4: spear},
		sell_prices=(9, 49),
	)

	assert ids(got, "Sell") == [
		"sell:0:10",
		"sell:0:50",
		"sell:4:10",
		"sell:4:50",
	]
	assert ids(got, "Destroy") == ["destroy:1", "destroy:4"]  # slot 0 is not legal, so slot 1


def test_identical_usable_items_are_offered_once():
	use = [1, 1, 1, 0, 1] + [0] * 7 + [1]
	ration, spear = (16, 1, 1, False, 0), (5, 1, 1, False, 0)
	got = options_from_masks(
		masks(Use={"InventoryItem": use}),
		item_kinds={0: ration, 1: ration, 2: ration, 3: ration, 4: spear},
	)

	assert ids(got, "Use") == ["use:0", "use:4"]


def test_give_gold_is_limited_to_nearby_targets():
	assert ids(options_from_masks(masks(), targets=[1, 2]), "GiveGold") == ["give_gold:1:1"]


def test_menu_stays_bounded():
	assert len(options_from_masks(masks(), targets=list(range(100)))) < 150


def test_action_for_returns_a_fresh_mapping():
	option = Option("move:north", "Move", {"Direction": 0})
	action = action_for(option)
	action["Move"]["Direction"] = 9
	assert option.args == {"Direction": 0}


def test_option_id_for_finds_the_menu_entry():
	assert option_id_for({"Move": {"Direction": 4}}, MENU) == "move:stay"
	assert option_id_for({"Move": {"Direction": 2}}, MENU) is None
	assert option_id_for({}, MENU) is None


def test_build_action_last_wins_per_head():
	menu = {option.option_id: option for option in MENU}
	action = build_action(["move:north", "move:stay"], menu)
	assert action == {"Move": {"Direction": 4}}


def test_validate_drops_unknown_head_and_keeps_legal():
	action = {"Jump": {"Direction": 0}, "Move": {"Direction": 0}}
	assert validate_action(action, MENU) == {"Move": {"Direction": 0}}


def test_validate_drops_args_not_in_the_menu():
	assert validate_action({"Move": {"Direction": 2}}, MENU) == {"Move": {"Direction": 4}}


def test_validate_falls_back_to_stay():
	assert validate_action({}, MENU) == {"Move": {"Direction": 4}}


def test_fallback_uses_the_first_option_without_stay():
	menu = (Option("attack:1:melee", "Attack", {"Style": 0, "Target": 1}),)
	assert fallback(menu) == {"Attack": {"Style": 0, "Target": 1}}


def test_fallback_without_options_is_empty():
	assert fallback(()) == {}


@pytest.mark.parametrize("option", MENU)
def test_every_menu_entry_round_trips(option):
	assert option_id_for(action_for(option), MENU) == option.option_id
