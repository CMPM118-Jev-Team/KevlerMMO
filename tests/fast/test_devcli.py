"""`mmo` must resolve every documented target without touching the repository."""

import sys
from pathlib import Path

import pytest

from scripts.devcli import REPO_ROOT, TASKS, resolve, usage


def test_tasks_forward_extra_args():
	command = resolve(["fast_tests", "-k", "orient"], REPO_ROOT, Path(sys.executable).parent)

	assert command[:2] == [sys.executable, "-m"]
	assert command[-2:] == ["-k", "orient"]


def test_every_task_target_exists():
	for name, argv in TASKS.items():
		for token in argv:
			if token.endswith(".py"):
				assert (REPO_ROOT / token).is_file(), f"{name}: {token}"


def test_python_path_runs_with_the_venv_interpreter(tmp_path):
	(tmp_path / "scripts").mkdir()
	script = tmp_path / "scripts" / "demo.py"
	script.write_text("print('hi')\n")

	command = resolve(["scripts/demo.py", "--flag"], tmp_path, tmp_path / "bin")

	assert command == [sys.executable, str(script), "--flag"]


def test_tools_come_from_the_given_bin_dir(tmp_path):
	(tmp_path / "bin").mkdir()
	tool = tmp_path / "bin" / "ruff"
	tool.write_text("")

	assert resolve(["ruff", "check", "."], tmp_path, tmp_path / "bin") == [str(tool), "check", "."]


def test_windows_tool_suffix_is_resolved(tmp_path):
	(tmp_path / "bin").mkdir()
	tool = tmp_path / "bin" / "ruff.exe"
	tool.write_text("")

	assert resolve(["ruff", "check", "."], tmp_path, tmp_path / "bin") == [str(tool), "check", "."]


def test_unknown_and_non_python_targets_are_rejected(tmp_path):
	(tmp_path / "notes.txt").write_text("x")

	with pytest.raises(ValueError):
		resolve(["notes.txt"], tmp_path, tmp_path / "bin")
	with pytest.raises(ValueError):
		resolve(["nope"], tmp_path, tmp_path / "bin")


def test_usage_lists_every_task():
	text = usage()

	for name in TASKS:
		assert name in text
