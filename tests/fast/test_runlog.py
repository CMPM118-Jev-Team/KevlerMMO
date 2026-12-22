"""Durable run logs: fsynced JSONL, checkpoints, caps and fatal API stops."""

import json
import time
from typing import ClassVar

import pytest

from llm_harness.runlog import (
	CallCapReached,
	CallRecorder,
	FatalAPIError,
	RunLog,
	call_record,
	heartbeat,
	log_decision,
)
from llm_harness.systemone import Response, SystemOneError


class FakeClient:
	def __init__(self, *outcomes) -> None:
		self.outcomes = list(outcomes)
		self.calls = []

	def system_one(self, state, questions):
		self.calls.append((state, questions))
		outcome = self.outcomes.pop(0)
		if isinstance(outcome, BaseException):
			raise outcome
		return outcome


class FakeSnapshot:
	task_text = "Eat 3 food."
	task_progress = 0.25
	task_completed = False
	reward = 0.1


class FakeDecision:
	action: ClassVar[dict] = {"Move": {"Direction": 1, "Target": 0}}
	option_id = "move:N"
	plan_id = None
	confidence = 0.8
	trigger = "no plan"
	source = "model"
	state: ClassVar[dict] = {"you": {"food": 5}}
	questions: ClassVar[dict] = {"action": {"type": "choice", "criteria": {"stay": "wait"}}}
	error = None

	def __init__(self, response=None):
		self.response = response


def response(model="jev-1.14.0"):
	return Response(model=model, answers={"action": {"choice": "stay"}}, latency_ms=12.0)


def test_append_and_checkpoint_are_visible_immediately(tmp_path):
	log = RunLog(tmp_path / "run", config={"seed": 1})
	log.append("calls.jsonl", {"call_id": 1})
	log.checkpoint("episode_0", {"length": [10, 20]})

	assert (tmp_path / "run" / "calls.jsonl").read_text().strip() == '{"call_id":1}'
	assert log.is_checkpointed("episode_0")
	assert log.read_checkpoint("episode_0") == {"length": [10, 20]}


def test_a_second_run_refuses_to_overwrite_without_resume(tmp_path):
	RunLog(tmp_path / "run", config={"seed": 1}).append("calls.jsonl", {"call_id": 1})

	with pytest.raises(FileExistsError):
		RunLog(tmp_path / "run", config={"seed": 1})


def test_resume_keeps_previous_records_and_rejects_another_config(tmp_path):
	first = RunLog(tmp_path / "run", config={"seed": 1})
	first.append("calls.jsonl", {"call_id": 1})

	second = RunLog(tmp_path / "run", config={"seed": 1}, resume=True)
	second.append("calls.jsonl", {"call_id": 2})

	assert [r["call_id"] for r in second.records("calls.jsonl")] == [1, 2]
	with pytest.raises(ValueError):
		RunLog(tmp_path / "run", config={"seed": 2}, resume=True)


def test_heartbeat_updates_the_job_file(tmp_path, monkeypatch):
	monkeypatch.setenv("MMO_JOB_DIR", str(tmp_path))
	heartbeat(progress=3)
	path = tmp_path / "heartbeat.json"
	first = json.loads(path.read_text())
	time.sleep(0.02)
	heartbeat(progress=4)

	assert first["progress"] == 3
	assert json.loads(path.read_text())["progress"] == 4


def test_runlog_heartbeat_updates_the_run_and_job_files(tmp_path, monkeypatch):
	job_dir = tmp_path / "job"
	run_dir = tmp_path / "run"
	monkeypatch.setenv("MMO_JOB_DIR", str(job_dir))
	log = RunLog(run_dir, config={"seed": 1})
	log.heartbeat(tick=7)

	run_heartbeat = json.loads((run_dir / "heartbeat.json").read_text())
	job_heartbeat = json.loads((job_dir / "heartbeat.json").read_text())
	assert run_heartbeat["tick"] == 7
	assert job_heartbeat == run_heartbeat


def test_resume_keeps_the_manifest_call_cap_when_no_new_cap_is_given(tmp_path):
	RunLog(tmp_path / "run", config={"seed": 1}, max_calls=5)
	resumed = RunLog(tmp_path / "run", config={"seed": 1}, resume=True)
	override = RunLog(tmp_path / "run", config={"seed": 1}, max_calls=2, resume=True)

	assert resumed.max_calls == 5
	assert override.max_calls == 2


def test_recorder_journals_each_call_and_writes_one_finished_record(tmp_path):
	log = RunLog(tmp_path / "run")
	client = FakeClient(response(), response())
	recorder = CallRecorder(client, log)
	decision = FakeDecision(response())

	with recorder.context(episode=0, tick=4, agent=7, reward=0.25):
		recorder.system_one({"you": {}}, {"action": {}})
		log_decision(recorder, log, decision, FakeSnapshot(), strategy="plan")

	started = log.records("calls_started.jsonl")
	finished = log.records("calls.jsonl")
	assert len(started) == 1
	assert started[0]["state"] == {"you": {}}
	assert len(finished) == 1
	assert finished[0]["episode"] == 0
	assert finished[0]["tick"] == 4
	assert finished[0]["agent"] == 7
	assert finished[0]["action"] == decision.action
	assert finished[0]["plan_age_ticks"] is None


def test_call_cap_counts_prior_calls_on_resume_and_blocks_the_next(tmp_path):
	log = RunLog(tmp_path / "run")
	first = CallRecorder(FakeClient(response(), response()), log, max_calls=2)
	first.system_one({}, {"action": {}})
	first.system_one({}, {"action": {}})

	client = FakeClient(response())
	resumed = CallRecorder(client, log, max_calls=2)
	with pytest.raises(CallCapReached):
		resumed.system_one({}, {"action": {}})
	assert client.calls == []
	assert len(log.records("calls_started.jsonl")) == 2


def test_a_billing_error_stops_the_run_and_is_logged(tmp_path):
	log = RunLog(tmp_path / "run")
	client = FakeClient(SystemOneError("HTTP 402: no credits", status=402), response())
	recorder = CallRecorder(client, log)

	with recorder.context(episode=1, tick=768, agent=3), pytest.raises(FatalAPIError) as caught:
		recorder.system_one({"you": {}}, {"action": {}})
	assert caught.value.status == 402
	failed = log.records("calls.jsonl")
	assert failed[0]["error_status"] == 402
	assert failed[0]["state"] == {"you": {}}

	with pytest.raises(FatalAPIError):
		recorder.system_one({}, {"action": {}})
	assert len(client.calls) == 1


def test_a_nonfatal_api_error_can_be_logged_with_its_fallback_decision(tmp_path):
	log = RunLog(tmp_path / "run")
	client = FakeClient(SystemOneError("HTTP 503", status=503))
	recorder = CallRecorder(client, log)
	decision = FakeDecision(None)
	decision.source = "error"
	decision.error = "HTTP 503"
	decision.state = {}
	decision.questions = {}

	with recorder.context(episode=0, tick=2, agent=1):
		with pytest.raises(SystemOneError):
			recorder.system_one({"you": {}}, {"action": {}})
		log_decision(recorder, log, decision, FakeSnapshot(), strategy="direct")

	record = log.records("calls.jsonl")[0]
	assert record["source"] == "error"
	assert record["error_status"] == 503
	assert record["state"] == {"you": {}}


def test_call_record_carries_state_and_task_fields():
	record = call_record(
		{"call_id": 4, "episode": 2, "tick": 99, "agent": 12},
		FakeDecision(response()),
		FakeSnapshot(),
		strategy="plan",
		plan_age_ticks=3,
	)

	assert record["call_id"] == 4
	assert record["task"] == "Eat 3 food."
	assert record["task_progress"] == 0.25
	assert record["plan_age_ticks"] == 3
	assert record["response"]["model"] == "jev-1.14.0"
