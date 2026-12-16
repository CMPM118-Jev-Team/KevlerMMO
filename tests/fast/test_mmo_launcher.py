"""`mmo` must find the venv in the POSIX and the Windows layout.

The Windows branch is exercised on Linux with a shell-script stand-in for
`python.exe`; the real `.exe` cannot run here, but the path selection and the
argument forwarding are the parts that break.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
needs_sh = pytest.mark.skipif(
	os.name == "nt" or shutil.which("sh") is None, reason="needs a POSIX shell"
)


def make_launcher(tmp_path, layout):
	"""A copy of `mmo` next to a fake venv at `layout`, plus a stub dispatcher."""
	launcher = tmp_path / "mmo"
	shutil.copy2(REPO / "mmo", launcher)
	scripts = tmp_path / "scripts"
	scripts.mkdir()
	(scripts / "devcli.py").write_text("")
	python = tmp_path / ".venv" / layout
	python.parent.mkdir(parents=True)
	python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
	python.chmod(0o755)
	return launcher


def run(launcher, *args):
	return subprocess.run(["sh", str(launcher), *args], text=True, capture_output=True, check=False)


def test_entry_points_keep_their_line_endings():
	"""CRLF breaks a shebang, and Git for Windows runs the hooks through sh."""
	attributes = (REPO / ".gitattributes").read_text()
	for pattern in ("mmo", ".githooks/*", "mmo.cmd"):
		assert pattern in attributes, f"{pattern} is not pinned"


def test_windows_launcher_uses_the_venv_and_the_same_dispatcher():
	text = (REPO / "mmo.cmd").read_text()

	assert ".venv\\Scripts\\python.exe" in text
	assert "scripts\\devcli.py" in text
	assert "%*" in text


@needs_sh
def test_posix_layout_is_used(tmp_path):
	launcher = make_launcher(tmp_path, "bin/python")

	result = run(launcher, "check")

	assert result.returncode == 0, result.stderr
	assert result.stdout.split() == [str(tmp_path / "scripts" / "devcli.py"), "check"]


@needs_sh
def test_windows_layout_is_used(tmp_path):
	launcher = make_launcher(tmp_path, "Scripts/python.exe")

	result = run(launcher, "fast_tests", "-k", "orient")

	assert result.returncode == 0, result.stderr
	assert result.stdout.split() == [
		str(tmp_path / "scripts" / "devcli.py"),
		"fast_tests",
		"-k",
		"orient",
	]


@needs_sh
def test_a_missing_venv_explains_how_to_create_it(tmp_path):
	launcher = tmp_path / "mmo"
	shutil.copy2(REPO / "mmo", launcher)

	result = run(launcher, "check")

	assert result.returncode == 1
	assert "scripts/dev_setup.py" in result.stderr


@needs_sh
def test_a_symlinked_launcher_resolves_back_to_its_directory(tmp_path):
	launcher = make_launcher(tmp_path, "bin/python")
	link = tmp_path / "with space" / "mmo link"
	link.parent.mkdir()
	link.symlink_to(launcher)

	result = run(link, "orient")

	assert result.returncode == 0, result.stderr
	assert result.stdout.split() == [str(tmp_path / "scripts" / "devcli.py"), "orient"]
