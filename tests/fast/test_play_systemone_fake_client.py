"""The FakeClient answers must not depend on thread scheduling or call grouping."""

import importlib.util
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "play_systemone.py"

spec = importlib.util.spec_from_file_location("play_systemone", SCRIPT)
play_systemone = importlib.util.module_from_spec(spec)
spec.loader.exec_module(play_systemone)

QUESTIONS = {
	"action": {
		"type": "choice",
		"criteria": {"stay": "Wait", "move": "Step", "attack": "Hit"},
	}
}
STATE = {"you": {"health": 100}}


def answers(client, names):
	return {
		name: client.system_one(STATE, {name: QUESTIONS["action"]}).answers[name]["choice"]
		for name in names
	}


def test_same_seed_answers_are_repeatable_under_any_call_order():
	one = answers(play_systemone.FakeClient(7), ["q1", "q2", "q3"])
	# Same questions, but asked one call at a time in a different order.
	two = answers(play_systemone.FakeClient(7), ["q3", "q1", "q2"])

	assert one["q1"] == two["q1"]
	assert one["q2"] == two["q2"]
	assert one["q3"] == two["q3"]


def test_prompt_strategy_is_selectable(monkeypatch):
	monkeypatch.setattr(sys, "argv", ["play_systemone.py", "--prompt-strategy", "full-json"])

	assert play_systemone.parse_args().prompt_strategy == "full-json"


def test_decision_strategy_is_selectable(monkeypatch):
	monkeypatch.setattr(sys, "argv", ["play_systemone.py", "--decision-strategy", "direct"])

	assert play_systemone.parse_args().decision_strategy == "direct"


def test_different_seeds_do_not_all_collide():
	choices = {
		seed: play_systemone.FakeClient(seed)
		.system_one(STATE, QUESTIONS)
		.answers["action"]["choice"]
		for seed in range(12)
	}

	assert len(set(choices.values())) > 1


def test_make_memory_helpers_creates_one_policy_and_memory_per_agent():
	args = SimpleNamespace(
		memory_recall=1,
		memory_insights=False,
		memory_bundle_size=20,
		memory_chat_adapter="anthropic",
		memory_embed="fake",
		prompt_strategy="full-json",
		decision_strategy="plan",
	)
	memories, make_policy = play_systemone.make_memory_helpers(args)
	client = play_systemone.FakeClient(0)
	barrier = threading.Barrier(8)

	def build(_agent_id):
		barrier.wait()  # force all workers to enter make_policy together
		return make_policy(3, client)

	with ThreadPoolExecutor(max_workers=8) as pool:
		policies = list(pool.map(build, range(8)))

	assert all(policy is policies[0] for policy in policies)
	assert list(memories) == [3]
