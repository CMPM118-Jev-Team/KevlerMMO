#!/usr/bin/env python3
"""One entry point for this project's scripts, tasks and tools.

Call it through `./mmo` at the repository root, which starts the project venv,
so nobody has to type `.venv/bin/python` or remember which script holds a task:

    ./mmo fast_tests
    ./mmo check
    ./mmo scripts/play_systemone.py --agents 8 --ticks 100
    ./mmo ruff check .

A task name runs the matching command; a `.py` path runs that file with the
venv Python; any other name is looked up in `.venv/bin` (ruff, pytest, tach).
Arguments after the target are forwarded unchanged, and `./mmo --list` shows
every task.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Task name typed after `mmo`, then the argv run with the venv Python.
TASKS = {
	"orient": ["scripts/orient.py"],
	"fast_tests": ["-m", "pytest", "tests/fast", "-q"],
	"check": ["scripts/check.py", "--fast"],
	"check_full": ["scripts/check.py", "--full"],
	"fix": ["scripts/check.py", "--fix"],
	"skills": ["scripts/sync_skills.py"],
	"setup": ["scripts/dev_setup.py"],
	"setup_check": ["scripts/dev_setup.py", "--check"],
	"job": ["scripts/job.py"],
	"download_models": ["scripts/download_decision_models.py"],
	"smoke": ["scripts/smoke_llm_env.py"],
	"play": ["scripts/play_systemone.py"],
	"eval": ["evaluate.py"],
	"train": ["train.py"],
	"slow_tests": ["-m", "pytest", "tests/slow", "-q", "-m", "slow"],
}


def usage() -> str:
	"""The help text, one line per task, so `--list` is the reference."""
	width = max(len(name) for name in TASKS)
	tasks = [f"  {name:<{width}}  {' '.join(argv)}" for name, argv in TASKS.items()]
	return "\n".join(
		[
			"usage: mmo <task|script.py|tool> [args...]",
			"",
			"tasks:",
			*tasks,
			"",
			"scripts:  any .py path runs with the project venv",
			"tools:    any tool in the venv (ruff, pytest, tach)",
			"examples: mmo fast_tests -k plan",
			"          mmo scripts/play_systemone.py --agents 8 --ticks 100",
		]
	)


def resolve(args: list[str], root: Path, bin_dir: Path) -> list[str]:
	"""The command line for `args`, or ValueError when the target is unknown."""
	target, rest = args[0], args[1:]
	if target in TASKS:
		return [sys.executable, *TASKS[target], *rest]
	script = root / target
	if script.suffix == ".py" and script.is_file():
		return [sys.executable, str(script), *rest]
	# Windows venvs name console tools `ruff.exe`, while the typed name has no
	# suffix, so the bare name is tried first and the `.exe` next.
	for name in (target, f"{target}.exe"):
		tool = bin_dir / name
		if tool.is_file():
			return [str(tool), *rest]
	raise ValueError(target)


def main(argv: list[str] | None = None) -> int:
	"""Dispatch one command and return its exit code."""
	args = list(sys.argv[1:] if argv is None else argv)
	if not args:
		print(usage())
		return 2
	if args[0] in {"-h", "--help", "help", "--list", "list"}:
		print(usage())
		return 0
	try:
		command = resolve(args, REPO_ROOT, Path(sys.executable).parent)
	except ValueError:
		print(f"mmo: unknown target {args[0]!r}", file=sys.stderr)
		print(usage(), file=sys.stderr)
		return 2
	return subprocess.run(command, cwd=REPO_ROOT).returncode


if __name__ == "__main__":
	sys.exit(main())
