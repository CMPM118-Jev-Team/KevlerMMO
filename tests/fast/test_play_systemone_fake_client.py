"""The FakeClient answers must not depend on thread scheduling or call grouping."""

import importlib.util
import json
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


def run_args(**overrides):
	defaults = {
		"backend": "systemone",
		"prompt_strategy": "full-json",
		"dry_run": True,
		"seed": 0,
		"model": None,
		"retries": 0,
	}
	return SimpleNamespace(**{**defaults, **overrides})


def test_backend_defaults_to_systemone_and_accepts_cef(monkeypatch):
	monkeypatch.setattr(sys, "argv", ["play_systemone.py"])
	assert play_systemone.parse_args().backend == "systemone"

	monkeypatch.setattr(sys, "argv", ["play_systemone.py", "--backend", "cef"])
	args = play_systemone.parse_args()
	assert args.backend == "cef"
	assert args.output_price_per_million == 0.0


def test_vision_map_is_refused_with_the_systemone_backend():
	error = play_systemone.backend_error(run_args(prompt_strategy="vision-map"))

	assert error is not None and "--backend cef" in error


def test_vision_map_with_cef_and_text_strategies_are_allowed():
	assert (
		play_systemone.backend_error(run_args(backend="cef", prompt_strategy="vision-map")) is None
	)
	assert play_systemone.backend_error(run_args(prompt_strategy="full-json")) is None


def test_dry_run_uses_the_fake_client_for_either_backend():
	for backend in ("systemone", "cef"):
		client = play_systemone.make_client(run_args(backend=backend))
		assert isinstance(client, play_systemone.FakeClient)


def test_cef_backend_builds_a_cef_client(monkeypatch):
	monkeypatch.setenv("CEF_API_KEY", "test-key")
	monkeypatch.setenv("CEF_BASE_URL", "https://cef.example/v1")
	monkeypatch.setenv("CEF_MODEL", "cef-24b")

	client = play_systemone.make_client(run_args(backend="cef", dry_run=False))

	assert isinstance(client, play_systemone.CefClient)
	assert client.model == "cef-24b"


def test_log_row_records_backend_and_hashes_the_image():
	image = "data:image/png;base64,AAAA"
	bundle = SimpleNamespace(
		name="vision-map",
		state={"map": {"image": "attached"}, play_systemone.IMAGE_KEY: image},
		questions={},
		token_estimate=300,
	)
	decision = play_systemone.Decision(action={}, source="model", bundle=bundle)

	row = play_systemone.decision_log_row(
		tick=1, agent_id=2, decision=decision, reward=0.0, terminated=False, backend="cef"
	)

	assert row["backend"] == "cef"
	logged = row["state"][play_systemone.IMAGE_KEY]
	assert logged.startswith("sha256:") and len(logged) == len("sha256:") + 64
	assert image not in json.dumps(row)
	assert bundle.state[play_systemone.IMAGE_KEY] == image  # the live state is untouched


def test_log_row_leaves_a_text_state_alone():
	assert play_systemone.loggable_state({"map": {"rows": ["..."]}}) == {"map": {"rows": ["..."]}}
	assert play_systemone.loggable_state(None) is None
