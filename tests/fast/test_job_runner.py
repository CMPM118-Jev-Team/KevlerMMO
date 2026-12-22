"""The detached job runner enforces a wall clock and kills stalled workers."""

import json
import os
import subprocess
import sys
import textwrap
import time

from scripts import job


def run(cmd, tmp_path, **kwargs):
	env = os.environ.copy()
	env["MMO_JOBS_ROOT"] = str(tmp_path / "jobs")
	return subprocess.run(
		[sys.executable, str(job.REPO_ROOT / "scripts" / "job.py"), *cmd],
		capture_output=True,
		text=True,
		env=env,
		timeout=10,
		**kwargs,
	)


def test_submit_returns_at_once_and_status_reports_the_result(tmp_path):
	submitted = run(
		["submit", "--name", "ok", "--", sys.executable, "-c", "print('hello')"], tmp_path
	)
	assert submitted.returncode == 0
	run_id = submitted.stdout.strip().splitlines()[0]

	waited = run(["wait", run_id, "--timeout", "5", "--json"], tmp_path)
	assert waited.returncode == 0
	manifest = json.loads(waited.stdout)
	assert manifest["status"] == "succeeded"
	assert manifest["exit_code"] == 0
	log = tmp_path / "jobs" / run_id / "job.log"
	assert "hello" in log.read_text()


def test_wall_clock_kills_the_worker_and_marks_timeout(tmp_path):
	submitted = run(
		[
			"submit",
			"--name",
			"slow",
			"--max-wall",
			"0.4",
			"--",
			sys.executable,
			"-c",
			"import time; time.sleep(30)",
		],
		tmp_path,
	)
	run_id = submitted.stdout.strip().splitlines()[0]

	waited = run(["wait", run_id, "--timeout", "5", "--json"], tmp_path)
	manifest = json.loads(waited.stdout)
	assert manifest["status"] == "timeout"
	assert waited.returncode == 1


def test_a_stalled_instrumented_worker_is_killed_before_the_wall_clock(tmp_path):
	script = textwrap.dedent(
		"""
		import os, sys, time
		from pathlib import Path
		sys.path.insert(0, os.environ["REPO"])
		from llm_harness.runlog import RunLog
		RunLog(Path(os.environ["MMO_JOB_DIR"]) / "worker-run").heartbeat(progress=1)
		time.sleep(30)
		"""
	)
	env = {"REPO": str(job.REPO_ROOT), **os.environ}
	submitted = subprocess.run(
		[
			sys.executable,
			str(job.REPO_ROOT / "scripts" / "job.py"),
			"submit",
			"--name",
			"stall",
			"--max-wall",
			"20",
			"--stall-timeout",
			"0.4",
			"--",
			sys.executable,
			"-c",
			script,
		],
		capture_output=True,
		text=True,
		env={**env, "MMO_JOBS_ROOT": str(tmp_path / "jobs")},
		timeout=10,
	)
	run_id = submitted.stdout.strip().splitlines()[0]
	waited = run(["wait", run_id, "--timeout", "5", "--json"], tmp_path)
	manifest = json.loads(waited.stdout)
	assert manifest["status"] == "stalled"
	assert "heartbeat" in manifest["error"]


def test_wait_returns_while_a_job_is_still_running(tmp_path):
	submitted = run(
		[
			"submit",
			"--name",
			"long",
			"--max-wall",
			"0.5",
			"--",
			sys.executable,
			"-c",
			"import time; time.sleep(5)",
		],
		tmp_path,
	)
	run_id = submitted.stdout.strip().splitlines()[0]

	waited = run(["wait", run_id, "--timeout", "0.1", "--json"], tmp_path)
	assert waited.returncode == 3
	assert json.loads(waited.stdout)["status"] in {"queued", "running"}
	finished = run(["wait", run_id, "--timeout", "5", "--json"], tmp_path)
	assert json.loads(finished.stdout)["status"] == "timeout"


def test_submit_rejects_nonpositive_limits_cleanly(tmp_path):
	for option, value in (("--max-wall", "0"), ("--stall-timeout", "-1")):
		result = run(
			["submit", "--name", "bad", option, value, "--", sys.executable, "-c", "pass"],
			tmp_path,
		)
		assert result.returncode == 2
		assert "must be positive" in result.stderr
		assert "Traceback" not in result.stderr


def test_kill_group_reaps_the_worker_before_the_grace_period():
	worker = subprocess.Popen(
		[sys.executable, "-c", "import time; time.sleep(30)"],
		start_new_session=True,
	)
	started = time.monotonic()
	job._kill_group(worker.pid, worker)
	elapsed = time.monotonic() - started
	assert worker.wait(timeout=5) != 0
	assert elapsed < job.KILL_GRACE_SECONDS
