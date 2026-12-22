"""Official eval harness: durable summaries and RNG continuation."""

import json
from types import SimpleNamespace

import pytest

from scripts import eval_official


def test_parse_args_defaults_to_one_episode():
	args = eval_official.parse_args(["--policy", "kev", "--out-dir", "runs/x"])
	assert args.episodes == 1
	assert (
		eval_official.parse_args(
			["--policy", "kev", "--out-dir", "runs/x", "--episodes", "4"]
		).episodes
		== 4
	)


def test_parse_args_rejects_nonpositive_episodes():
	with pytest.raises(SystemExit) as caught:
		eval_official.parse_args(["--policy", "kev", "--out-dir", "runs/x", "--episodes", "0"])
	assert caught.value.code == 2


def test_rng_state_round_trip_restores_draws_and_directions():
	from nmmo.lib import seeding

	rng = seeding.np_random(7)[0]
	env = SimpleNamespace(_np_random=rng)
	rng.random()
	rng.integers(0, 100)
	rng.get_direction()
	state = json.loads(json.dumps(eval_official.capture_rng_state(env)))
	expected_draw = rng.random()
	expected_int = int(rng.integers(0, 100))
	expected_direction = int(rng.get_direction())

	rng.random()
	rng.get_direction()
	eval_official.restore_rng_state(env, state)

	assert rng.random() == expected_draw
	assert int(rng.integers(0, 100)) == expected_int
	assert int(rng.get_direction()) == expected_direction


def test_write_summary_keeps_partial_results_out_of_the_official_file(tmp_path):
	runlog = eval_official.RunLog(tmp_path / "run", config={"seed": 1})
	args = SimpleNamespace(policy="kev", seed=1, episodes=4, decision_strategy="plan")
	summary = eval_official.write_summary(
		runlog,
		tmp_path / "run",
		args,
		{"length": [10, 20]},
		{"agent_ticks": 3},
		{"latencies": [5.0]},
		1.5,
		[0],
		True,
		"RuntimeError: boom",
	)

	assert summary["status"] == "aborted"
	assert summary["aborted"] is True
	assert summary["result_path"].endswith("eval_pve_1.partial.json")
	assert not (tmp_path / "run" / "eval_pve_1.json").exists()
	assert (tmp_path / "run" / "eval_pve_1.partial.json").exists()
	on_disk = json.loads((tmp_path / "run" / "harness_summary.json").read_text())
	assert on_disk["status"] == "aborted"
	assert runlog.manifest["status"] == "aborted"


def test_write_summary_writes_the_official_result_when_all_episodes_complete(tmp_path):
	runlog = eval_official.RunLog(tmp_path / "run", config={"seed": 1}, max_calls=9)
	args = SimpleNamespace(policy="kev", seed=1, episodes=2, decision_strategy="direct")
	summary = eval_official.write_summary(
		runlog,
		tmp_path / "run",
		args,
		{"length": [1, 2]},
		{"agent_ticks": 4},
		{"latencies": []},
		1.0,
		[0, 1],
		False,
		None,
	)

	assert summary["status"] == "complete"
	assert summary["max_calls"] == 9
	assert summary["result_path"] == str(tmp_path / "run" / "eval_pve_1.json")
	assert (tmp_path / "run" / "eval_pve_1.json").exists()
	assert not (tmp_path / "run" / "eval_pve_1.partial.json").exists()


def test_main_marks_an_unexpected_setup_error_aborted(tmp_path, monkeypatch):
	def fail_env(_config):
		raise RuntimeError("boom")

	monkeypatch.setattr(eval_official.nmmo, "Env", fail_env)
	code = eval_official.main(["--policy", "kev", "--out-dir", str(tmp_path / "run")])

	assert code == 2
	summary = json.loads((tmp_path / "run" / "harness_summary.json").read_text())
	assert summary["status"] == "aborted"
	assert "RuntimeError: boom" in summary["error"]
	assert not (tmp_path / "run" / "eval_pve_1.json").exists()
	assert (tmp_path / "run" / "eval_pve_1.partial.json").exists()
	manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
	assert manifest["status"] == "aborted"
