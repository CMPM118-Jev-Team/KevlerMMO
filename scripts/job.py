#!/usr/bin/env python3
"""Detached job runner with a hard wall clock and a stall watchdog.

Usage:
    ./mmo job submit --name eval --max-wall 3600 -- ./mmo scripts/eval_official.py ...
    ./mmo job status <run-id>
    ./mmo job wait <run-id> --timeout 30
    ./mmo job list

Every job lives in ``runs/jobs/<run-id>/`` with ``manifest.json``, ``job.log``
and a heartbeat file. The supervisor owns the worker's process group and kills
it on timeout or when an instrumented worker stops updating its heartbeat.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
JOBS_ROOT = REPO_ROOT / "runs" / "jobs"
DEFAULT_MAX_WALL = 600.0
DEFAULT_STALL = 120.0
POLL_SECONDS = 0.1
KILL_GRACE_SECONDS = 1.5


def _now_iso() -> str:
	return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jobs_root() -> Path:
	return Path(os.environ.get("MMO_JOBS_ROOT", str(JOBS_ROOT)))


def _run_dir(run_id: str) -> Path:
	return jobs_root() / run_id


def _manifest_path(run_id: str) -> Path:
	return _run_dir(run_id) / "manifest.json"


def _read_manifest(run_id: str) -> dict:
	return json.loads(_manifest_path(run_id).read_text(encoding="utf-8"))


def _write_manifest(run_id: str, manifest: dict) -> None:
	from llm_harness.runlog import atomic_write_json

	atomic_write_json(_manifest_path(run_id), manifest)


def _slug(text: str) -> str:
	value = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
	return value[:32] or "job"


def _pid_alive(pid: int | None) -> bool:
	if not pid:
		return False
	try:
		os.kill(pid, 0)
	except ProcessLookupError:
		return False
	except PermissionError:
		return True
	return True


def _kill_group(pid: int, worker: subprocess.Popen | None = None) -> None:
	try:
		os.killpg(pid, signal.SIGTERM)
	except ProcessLookupError:
		return
	deadline = time.monotonic() + KILL_GRACE_SECONDS
	while time.monotonic() < deadline:
		if worker is not None:
			worker.poll()
		try:
			os.killpg(pid, 0)
		except ProcessLookupError:
			return
		time.sleep(0.05)
	try:
		os.killpg(pid, signal.SIGKILL)
	except ProcessLookupError:
		return


def submit(
	name: str,
	command: list[str],
	*,
	max_wall: float = DEFAULT_MAX_WALL,
	stall_timeout: float = DEFAULT_STALL,
	cwd: str | Path | None = None,
) -> str:
	"""Start a detached supervisor and return its run id immediately."""
	if max_wall <= 0:
		raise ValueError("max_wall must be positive")
	if stall_timeout <= 0:
		raise ValueError("stall_timeout must be positive")
	stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
	run_id = f"{stamp}-{_slug(name)}-{secrets.token_hex(3)}"
	run_dir = _run_dir(run_id)
	run_dir.mkdir(parents=True, exist_ok=False)
	manifest = {
		"run_id": run_id,
		"name": name,
		"command": command,
		"cwd": str(Path(cwd).resolve() if cwd else Path.cwd()),
		"status": "queued",
		"started_at": time.time(),
		"started_iso": _now_iso(),
		"ended_at": None,
		"exit_code": None,
		"error": None,
		"max_wall_s": float(max_wall),
		"stall_timeout_s": float(stall_timeout),
		"supervisor_pid": None,
		"worker_pid": None,
		"run_dir": str(run_dir),
		"log": str(run_dir / "job.log"),
		"heartbeat": str(run_dir / "heartbeat.json"),
	}
	_write_manifest(run_id, manifest)
	with open(run_dir / "supervisor.log", "ab") as log:
		subprocess.Popen(
			[sys.executable, __file__, "_supervise", run_id],
			cwd=REPO_ROOT,
			stdin=subprocess.DEVNULL,
			stdout=log,
			stderr=subprocess.STDOUT,
			start_new_session=True,
			close_fds=True,
		)
	return run_id


def _supervise(run_id: str) -> int:
	manifest = _read_manifest(run_id)
	run_dir = _run_dir(run_id)
	manifest.update({"status": "running", "supervisor_pid": os.getpid()})
	_write_manifest(run_id, manifest)
	env = os.environ.copy()
	env.update(
		{
			"MMO_JOB_DIR": str(run_dir),
			"MMO_RUN_ID": run_id,
			"PYTHONUNBUFFERED": "1",
		}
	)
	log_path = run_dir / "job.log"
	with open(log_path, "ab") as log:
		try:
			worker = subprocess.Popen(
				manifest["command"],
				cwd=manifest.get("cwd") or str(REPO_ROOT),
				stdin=subprocess.DEVNULL,
				stdout=log,
				stderr=subprocess.STDOUT,
				start_new_session=True,
				env=env,
				close_fds=True,
			)
		except OSError as exc:
			manifest.update(
				{
					"status": "failed",
					"error": f"could not start worker: {exc}",
					"ended_at": time.time(),
				}
			)
			_write_manifest(run_id, manifest)
			return 1
		manifest["worker_pid"] = worker.pid
		_write_manifest(run_id, manifest)
		started = time.monotonic()
		heartbeat_path = run_dir / "heartbeat.json"
		reason: str | None = None
		error: str | None = None
		while True:
			code = worker.poll()
			if code is not None:
				break
			now = time.monotonic()
			wall = now - started
			if wall > manifest["max_wall_s"]:
				reason = "timeout"
				error = f"wall clock exceeded after {wall:.1f}s"
				_kill_group(worker.pid, worker)
				code = worker.wait()
				break
			if manifest["stall_timeout_s"] > 0 and heartbeat_path.exists():
				age = time.time() - heartbeat_path.stat().st_mtime
				if age > manifest["stall_timeout_s"]:
					reason = "stalled"
					error = f"no heartbeat for {age:.1f}s"
					_kill_group(worker.pid, worker)
					code = worker.wait()
					break
			time.sleep(POLL_SECONDS)
		status = reason or ("succeeded" if code == 0 else "failed")
		manifest.update(
			{
				"status": status,
				"exit_code": code,
				"error": error,
				"ended_at": time.time(),
			}
		)
		_write_manifest(run_id, manifest)
		return 0 if status == "succeeded" else 1


def wait(run_id: str, timeout: float = 30.0) -> dict:
	"""Poll a job for at most ``timeout`` seconds and return its manifest."""
	deadline = time.monotonic() + max(0.0, timeout)
	while True:
		manifest = _read_manifest(run_id)
		if (
			manifest["status"] in {"queued", "running"}
			and manifest.get("supervisor_pid")
			and not _pid_alive(manifest.get("supervisor_pid"))
		):
			manifest["status"] = "failed"
			manifest["error"] = manifest.get("error") or "supervisor exited"
			_write_manifest(run_id, manifest)
			return manifest
		if manifest["status"] not in {"queued", "running"}:
			return manifest
		if time.monotonic() >= deadline:
			return manifest
		time.sleep(POLL_SECONDS)


def _print_manifest(manifest: dict, *, as_json: bool = False) -> None:
	if as_json:
		print(json.dumps(manifest, indent=2))
		return
	elapsed = (manifest.get("ended_at") or time.time()) - manifest.get("started_at", time.time())
	print(
		f"{manifest['run_id']} {manifest['status']} "
		f"exit={manifest.get('exit_code')} elapsed={elapsed:.1f}s dir={manifest.get('run_dir')}"
	)
	if manifest.get("error"):
		print(f"error: {manifest['error']}")


def _parse_submit(argv: list[str]) -> tuple[str, list[str], float, float, str | None]:
	if "--" in argv:
		split = argv.index("--")
		options, command = argv[:split], argv[split + 1 :]
	else:
		options, command = argv, []
	if not command:
		raise SystemExit("job submit: pass the command after `--`")
	parser = argparse.ArgumentParser(prog="job submit", add_help=True)
	parser.add_argument("--name", default="job")
	parser.add_argument("--max-wall", type=float, default=DEFAULT_MAX_WALL)
	parser.add_argument("--stall-timeout", type=float, default=DEFAULT_STALL)
	parser.add_argument("--cwd", default=None)
	args = parser.parse_args(options)
	if args.max_wall <= 0:
		parser.error("--max-wall must be positive")
	if args.stall_timeout <= 0:
		parser.error("--stall-timeout must be positive")
	return args.name, command, args.max_wall, args.stall_timeout, args.cwd


def main(argv: list[str] | None = None) -> int:
	argv = list(sys.argv[1:] if argv is None else argv)
	if not argv or argv[0] in {"-h", "--help", "help"}:
		print(__doc__.strip())
		return 0
	command = argv[0]
	if command == "_supervise":
		return _supervise(argv[1])
	if command == "submit":
		name, worker_command, max_wall, stall_timeout, cwd = _parse_submit(argv[1:])
		run_id = submit(
			name,
			worker_command,
			max_wall=max_wall,
			stall_timeout=stall_timeout,
			cwd=cwd,
		)
		print(run_id)
		print(f"log {_run_dir(run_id) / 'job.log'}", file=sys.stderr)
		return 0
	if command == "status":
		if len(argv) < 2:
			raise SystemExit("job status: missing run id")
		manifest = _read_manifest(argv[1])
		_print_manifest(manifest, as_json="--json" in argv[2:])
		return 0 if manifest["status"] == "succeeded" else 1
	if command == "wait":
		if len(argv) < 2:
			raise SystemExit("job wait: missing run id")
		parser = argparse.ArgumentParser(prog="job wait")
		parser.add_argument("run_id")
		parser.add_argument("--timeout", type=float, default=30.0)
		parser.add_argument("--json", action="store_true")
		args = parser.parse_args(argv[1:])
		manifest = wait(args.run_id, args.timeout)
		_print_manifest(manifest, as_json=args.json)
		if manifest["status"] == "succeeded":
			return 0
		if manifest["status"] in {"queued", "running"}:
			return 3
		return 1
	if command == "list":
		root = jobs_root()
		if not root.exists():
			return 0
		for path in sorted(root.iterdir(), key=lambda item: item.name):
			manifest_path = path / "manifest.json"
			if manifest_path.exists():
				try:
					manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
				except json.JSONDecodeError:
					continue
				_print_manifest(manifest)
		return 0
	raise SystemExit(f"job: unknown command {command!r}")


if __name__ == "__main__":
	sys.path.insert(0, str(REPO_ROOT))
	raise SystemExit(main())
