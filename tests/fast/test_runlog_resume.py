"""A killed or billing-aborted run keeps its work and resumes without redoing units."""

import json
import os
import subprocess
import sys
from pathlib import Path

WORKER = r"""
import json, os, signal, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, os.environ["REPO"])
from llm_harness.runlog import CallRecorder, FatalAPIError, RunLog, log_decision
from llm_harness.systemone import Response, SystemOneError

class Fake:
    def __init__(self):
        self.n = 0
    def system_one(self, state, questions):
        with open(os.environ["PAID_LOG"], "a") as handle:
            handle.write(json.dumps({"unit": state["unit"]}) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.n += 1
        if int(os.environ.get("FAIL_402", "0")) == self.n:
            raise SystemOneError("HTTP 402: no credits", status=402)
        return Response(model="fake", answers={"action": {"choice": "stay"}}, latency_ms=1.0)

class Snap:
    task_text = "Eat 3 food."
    task_progress = 0.0
    task_completed = False
    reward = 0.0

out = os.environ["RUN_DIR"]
resume = os.environ.get("RESUME") == "1"
runlog = RunLog(out, config={"seed": 1}, resume=resume)
recorder = CallRecorder(Fake(), runlog, max_calls=100)
for unit in range(2):
    name = f"unit_{unit}"
    if runlog.is_checkpointed(name):
        continue
    try:
        for index in range(2):
            with recorder.context(episode=0, tick=index, agent=unit, unit=unit):
                response = recorder.system_one({"unit": unit, "i": index}, {"action": {}})
                decision = SimpleNamespace(
                    action={"Move": {"Direction": 4, "Target": 0}},
                    option_id="stay",
                    plan_id=None,
                    confidence=1.0,
                    response=response,
                    state={},
                    questions={},
                    trigger=None,
                    source="model",
                    error=None,
                )
                log_decision(recorder, runlog, decision, Snap(), strategy="direct")
        runlog.checkpoint(name, {"unit": unit})
    except FatalAPIError as exc:
        runlog.write_json("aborted.json", {"unit": unit, "error": str(exc)})
        sys.exit(2)
    if os.environ.get("KILL_AFTER_UNIT") == str(unit) and not resume:
        os.kill(os.getpid(), signal.SIGKILL)
"""


def run_worker(tmp_path, **env_extra):
	env = os.environ.copy()
	env.update(
		{
			"REPO": str(Path(__file__).resolve().parents[2]),
			"RUN_DIR": str(tmp_path / "run"),
			"PAID_LOG": str(tmp_path / "paid.jsonl"),
			"PYTHONUNBUFFERED": "1",
			**env_extra,
		}
	)
	return subprocess.run(
		[sys.executable, "-c", WORKER],
		env=env,
		capture_output=True,
		text=True,
		timeout=15,
	)


def paid_units(tmp_path):
	lines = (tmp_path / "paid.jsonl").read_text().splitlines()
	return [json.loads(line)["unit"] for line in lines]


def records(tmp_path, name):
	path = tmp_path / "run" / name
	return [json.loads(line) for line in path.read_text().splitlines()]


def test_sigkill_after_a_checkpoint_keeps_records_and_resume_skips_the_done_unit(tmp_path):
	killed = run_worker(tmp_path, KILL_AFTER_UNIT="0")
	assert killed.returncode != 0
	assert paid_units(tmp_path) == [0, 0]
	assert (tmp_path / "run" / "checkpoints" / "unit_0.json").exists()
	assert len(records(tmp_path, "calls.jsonl")) == 2

	resumed = run_worker(tmp_path, RESUME="1")
	assert resumed.returncode == 0, resumed.stderr
	assert paid_units(tmp_path) == [0, 0, 1, 1]
	assert len(records(tmp_path, "calls.jsonl")) == 4
	assert (tmp_path / "run" / "checkpoints" / "unit_1.json").exists()


def test_402_keeps_the_failed_call_and_resume_does_not_redo_completed_units(tmp_path):
	aborted = run_worker(tmp_path, FAIL_402="4")
	assert aborted.returncode == 2
	assert paid_units(tmp_path) == [0, 0, 1, 1]
	assert (tmp_path / "run" / "checkpoints" / "unit_0.json").exists()
	assert not (tmp_path / "run" / "checkpoints" / "unit_1.json").exists()
	failed = [r for r in records(tmp_path, "calls.jsonl") if r.get("error_status") == 402]
	assert len(failed) == 1
	assert failed[0]["state"] == {"unit": 1, "i": 1}

	resumed = run_worker(tmp_path, RESUME="1")
	assert resumed.returncode == 0, resumed.stderr
	assert paid_units(tmp_path).count(0) == 2
	assert (tmp_path / "run" / "checkpoints" / "unit_1.json").exists()
	assert len({r["call_id"] for r in records(tmp_path, "calls_started.jsonl")}) == 6
	assert any(r.get("error_status") == 402 for r in records(tmp_path, "calls.jsonl"))
