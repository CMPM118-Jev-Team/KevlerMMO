"""Durable artifacts for long or paid runs.

A run owns a directory that holds its manifest, append-only logs, checkpoints
and heartbeat. Every append is flushed and fsynced, JSON is replaced
atomically, and a model client wrapper enforces a call cap and stops the run
on authentication or billing errors. Standard library only; no nmmo imports,
so the fast lane can test it.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from llm_harness.systemone import SystemOneError

#: Statuses that will not succeed without human action: stop the whole run.
FATAL_STATUSES = frozenset({401, 402, 403})


class FatalAPIError(RuntimeError):
	"""A paid API error that must stop the run instead of falling back."""

	def __init__(self, message: str, *, status: int | None = None) -> None:
		super().__init__(message)
		self.status = status


class CallCapReached(RuntimeError):
	"""The run reached its reserved model-call budget."""

	def __init__(self, max_calls: int) -> None:
		super().__init__(f"model call cap reached ({max_calls} calls)")
		self.max_calls = max_calls


def _fsync_dir(path: Path) -> None:
	try:
		fd = os.open(path, os.O_RDONLY)
	except OSError:
		return
	try:
		os.fsync(fd)
	finally:
		os.close(fd)


def atomic_write_json(path: str | Path, data: Any) -> None:
	"""Write JSON via a sibling temp file, fsync and atomic rename."""
	target = Path(path)
	target.parent.mkdir(parents=True, exist_ok=True)
	tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
	with open(tmp, "w", encoding="utf-8") as handle:
		json.dump(data, handle, ensure_ascii=False, indent=2)
		handle.write("\n")
		handle.flush()
		os.fsync(handle.fileno())
	os.replace(tmp, target)
	_fsync_dir(target.parent)


def append_jsonl(path: str | Path, record: dict) -> None:
	"""Append one JSON line and fsync it before returning."""
	target = Path(path)
	target.parent.mkdir(parents=True, exist_ok=True)
	line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
	with open(target, "a", encoding="utf-8") as handle:
		handle.write(line)
		handle.flush()
		os.fsync(handle.fileno())


def read_jsonl(path: str | Path) -> Iterator[dict]:
	"""Read JSONL records, skipping a malformed trailing line from a crash."""
	target = Path(path)
	if not target.exists():
		return
	lines = target.read_text(encoding="utf-8").splitlines()
	for index, line in enumerate(lines):
		if not line.strip():
			continue
		try:
			yield json.loads(line)
		except json.JSONDecodeError:
			if index == len(lines) - 1:
				continue
			raise


def heartbeat(run_dir: str | Path | None = None, **info: Any) -> None:
	"""Record liveness for the job watchdog, or for the active `MMO_JOB_DIR`."""
	directory = run_dir if run_dir is not None else os.environ.get("MMO_JOB_DIR")
	if not directory:
		return
	atomic_write_json(Path(directory) / "heartbeat.json", {"ts": time.time(), **info})


class RunLog:
	"""One run directory with atomic manifest, checkpoints and fsynced logs."""

	def __init__(
		self,
		run_dir: str | Path,
		*,
		config: dict | None = None,
		max_calls: int = 0,
		resume: bool = False,
	) -> None:
		self.dir = Path(run_dir)
		self._lock = threading.RLock()
		manifest_path = self.dir / "manifest.json"
		existing = manifest_path.exists()
		if not resume and (existing or (self.dir.exists() and any(self.dir.iterdir()))):
			raise FileExistsError(
				f"{self.dir} already contains a run; use --resume or a fresh directory"
			)
		self.dir.mkdir(parents=True, exist_ok=True)
		if resume and existing:
			self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
			if config is not None and self.manifest.get("config") not in (None, config):
				raise ValueError(f"{self.dir}: config does not match the existing manifest")
		else:
			self.manifest = {
				"created_at": time.time(),
				"config": config or {},
				"max_calls": max_calls,
				"status": "running",
			}
			self._write_manifest()
		self.max_calls = max_calls or int(self.manifest.get("max_calls") or 0)

	def _write_manifest(self) -> None:
		atomic_write_json(self.dir / "manifest.json", self.manifest)

	def update_manifest(self, **fields: Any) -> None:
		"""Merge fields into the manifest atomically."""
		with self._lock:
			self.manifest.update(fields)
			self._write_manifest()

	def heartbeat(self, **info: Any) -> None:
		"""Update this run's heartbeat and the active job heartbeat, if any."""
		payload = {"ts": time.time(), **info}
		atomic_write_json(self.dir / "heartbeat.json", payload)
		job_dir = os.environ.get("MMO_JOB_DIR")
		if job_dir:
			atomic_write_json(Path(job_dir) / "heartbeat.json", payload)

	def append(self, name: str, record: dict) -> None:
		"""Append one fsynced JSONL record to a file under this run."""
		with self._lock:
			append_jsonl(self.dir / name, record)

	def write_json(self, name: str, data: Any) -> None:
		"""Atomically write a JSON artifact under this run."""
		with self._lock:
			atomic_write_json(self.dir / name, data)

	def read_json(self, name: str, default: Any = None) -> Any:
		path = self.dir / name
		if not path.exists():
			return default
		return json.loads(path.read_text(encoding="utf-8"))

	def records(self, name: str) -> list[dict]:
		return list(read_jsonl(self.dir / name))

	def checkpoint(self, name: str, data: Any) -> None:
		"""Mark one unit complete with its atomic result artifact."""
		self.write_json(f"checkpoints/{name}.json", data)

	def is_checkpointed(self, name: str) -> bool:
		return (self.dir / f"checkpoints/{name}.json").exists()

	def read_checkpoint(self, name: str) -> Any:
		path = self.dir / f"checkpoints/{name}.json"
		if not path.exists():
			return None
		return json.loads(path.read_text(encoding="utf-8"))


class CallRecorder:
	"""Wrap a System One client: reserve calls, keep a crash journal, stop fatal.

	Every model call first appends and fsyncs a ``calls_started.jsonl`` entry
	with its context, state and questions. The caller then appends the complete
	finished record to ``calls.jsonl`` after resolving the decision. A crash
	mid-call still leaves the request in the journal, and a resumed run counts
	it against the cap.
	"""

	def __init__(self, client: Any, runlog: RunLog, *, max_calls: int = 0) -> None:
		self.client = client
		self.runlog = runlog
		self.max_calls = max(0, int(max_calls))
		self._lock = threading.Lock()
		self._local = threading.local()
		self._abort: FatalAPIError | None = None
		started = runlog.records("calls_started.jsonl")
		self._reserved = len(started)
		self._next_id = 1 + max((int(r.get("call_id", 0)) for r in started), default=0)

	@contextlib.contextmanager
	def context(self, **fields: Any) -> Iterator[None]:
		"""Attach run metadata to model calls made on this thread."""
		previous = getattr(self._local, "context", None)
		previous_exchange = getattr(self._local, "exchange", None)
		self._local.context = dict(fields)
		self._local.exchange = None
		try:
			yield
		finally:
			self._local.context = previous
			self._local.exchange = previous_exchange

	def last_exchange(self) -> dict | None:
		"""The pending exchange for the last call on this thread, or None."""
		return getattr(self._local, "exchange", None)

	def _context(self) -> dict:
		return dict(getattr(self._local, "context", None) or {})

	def system_one(self, state: Any, questions: dict[str, dict]) -> Any:
		context = self._context()
		with self._lock:
			if self._abort is not None:
				raise self._abort
			if self.max_calls and self._reserved >= self.max_calls:
				raise CallCapReached(self.max_calls)
			call_id = self._next_id
			self._next_id += 1
			self._reserved += 1
			exchange = {
				"call_id": call_id,
				"ts": time.time(),
				**context,
				"state": state,
				"questions": questions,
			}
			self.runlog.append("calls_started.jsonl", exchange)
		self._local.exchange = exchange
		try:
			response = self.client.system_one(state, questions)
		except SystemOneError as exc:
			exchange["error"] = str(exc)
			exchange["error_status"] = exc.status
			exchange["logged"] = False
			if exc.status in FATAL_STATUSES:
				fatal = FatalAPIError(str(exc), status=exc.status)
				with self._lock:
					self._abort = fatal
				self.runlog.append("calls.jsonl", {**exchange, "source": "error"})
				exchange["logged"] = True
				raise fatal from exc
			raise
		except BaseException as exc:
			exchange["error"] = f"{type(exc).__name__}: {exc}"
			exchange["error_status"] = None
			exchange["logged"] = False
			raise
		exchange["response"] = {
			"model": response.model,
			"answers": response.answers,
			"input_tokens": response.input_tokens,
			"output_tokens": response.output_tokens,
			"latency_ms": response.latency_ms,
		}
		exchange["logged"] = False
		return response

	def abort_if_fatal(self) -> None:
		"""Raise the stored fatal error, if any thread hit one."""
		with self._lock:
			if self._abort is not None:
				raise self._abort


def call_record(
	exchange: dict | None,
	decision: Any,
	snapshot: Any,
	*,
	strategy: str = "",
	plan_age_ticks: int | None = None,
) -> dict:
	"""Build the finished ``calls.jsonl`` record for one model call."""
	exchange = exchange or {}
	response = getattr(decision, "response", None) if decision is not None else None
	return {
		"call_id": exchange.get("call_id"),
		"ts": exchange.get("ts", time.time()),
		"episode": exchange.get("episode"),
		"tick": exchange.get("tick"),
		"agent": exchange.get("agent"),
		"task": getattr(snapshot, "task_text", None),
		"task_progress": getattr(snapshot, "task_progress", None),
		"task_completed": getattr(snapshot, "task_completed", None),
		"reward": getattr(snapshot, "reward", exchange.get("reward")),
		"strategy": strategy,
		"state": (
			getattr(decision, "state", None)
			if decision is not None and getattr(decision, "state", None)
			else exchange.get("state")
		),
		"questions": (
			getattr(decision, "questions", None)
			if decision is not None and getattr(decision, "questions", None)
			else exchange.get("questions")
		),
		"response": None
		if response is None
		else {
			"model": response.model,
			"answers": response.answers,
			"input_tokens": response.input_tokens,
			"output_tokens": response.output_tokens,
			"latency_ms": response.latency_ms,
		},
		"action": getattr(decision, "action", None),
		"option_id": getattr(decision, "option_id", None),
		"plan_id": getattr(decision, "plan_id", None),
		"plan_age_ticks": plan_age_ticks,
		"confidence": getattr(decision, "confidence", None),
		"trigger": getattr(decision, "trigger", None),
		"source": getattr(decision, "source", None),
		"error": getattr(decision, "error", exchange.get("error")),
		"error_status": exchange.get("error_status"),
	}


def log_decision(
	recorder: CallRecorder,
	runlog: RunLog,
	decision: Any,
	snapshot: Any,
	**fields: Any,
) -> None:
	"""Append the finished record for the model exchange just taken, if any."""
	exchange = recorder.last_exchange()
	if exchange is None or exchange.get("logged"):
		return
	strategy = fields.pop("strategy", "")
	plan_age_ticks = fields.pop("plan_age_ticks", None)
	record = call_record(
		exchange, decision, snapshot, strategy=strategy, plan_age_ticks=plan_age_ticks
	)
	runlog.append("calls.jsonl", record)
	exchange["logged"] = True
