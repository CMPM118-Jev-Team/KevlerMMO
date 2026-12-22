"""SessionStart bootstrap must verify setup before the agent reads any code."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import dev_setup

REPO = Path(dev_setup.__file__).resolve().parents[1]


def test_bootstrap_skips_setup_when_check_passes(monkeypatch, capsys):
	calls = []
	monkeypatch.setattr(dev_setup, "check_mode", lambda root: calls.append("check") or 0)
	monkeypatch.setattr(dev_setup, "setup", lambda root: calls.append("setup") or 1)
	assert dev_setup.agent_bootstrap(Path(".")) == 0
	assert calls == ["check"]
	assert "never push" in capsys.readouterr().out


def test_bootstrap_repairs_a_failed_check(monkeypatch, capsys):
	calls = []
	monkeypatch.setattr(dev_setup, "check_mode", lambda root: calls.append("check") or 1)
	monkeypatch.setattr(dev_setup, "setup", lambda root: calls.append("setup") or 0)
	assert dev_setup.agent_bootstrap(Path(".")) == 0
	assert calls == ["check", "setup"]
	assert "Setup verified" in capsys.readouterr().out


def test_bootstrap_reports_a_failed_setup(monkeypatch, capsys):
	monkeypatch.setattr(dev_setup, "check_mode", lambda root: 1)
	monkeypatch.setattr(dev_setup, "setup", lambda root: 1)
	assert dev_setup.agent_bootstrap(Path(".")) == 1
	assert "Setup FAILED" in capsys.readouterr().err


def fake_result(returncode=0):
	return subprocess.CompletedProcess([], returncode)


def install_hooks_in(root):
	"""Create the two hooks in `root`, executable, as the checkout has them."""
	hooks = root / dev_setup.HOOKS_PATH
	hooks.mkdir(parents=True)
	for name in dev_setup.HOOK_TYPES:
		hook = hooks / name
		hook.write_text("#!/bin/sh\n")
		hook.chmod(0o755)


def test_hooks_are_checked_in_executable_and_free_of_absolute_paths():
	for name in dev_setup.HOOK_TYPES:
		hook = REPO / dev_setup.HOOKS_PATH / name
		assert hook.is_file(), f"missing {hook}"
		assert dev_setup.is_executable(hook), f"not executable: {hook}"
	# A baked-in interpreter is the bug this design exists to prevent.
	body = (REPO / dev_setup.HOOKS_PATH / "_hook.sh").read_text()
	assert "INSTALL_PYTHON" not in body
	assert "/home/" not in body


def test_is_executable_matches_the_platform(tmp_path):
	plain = tmp_path / "plain"
	plain.write_text("")

	assert dev_setup.is_executable(plain) is (os.name == "nt")


def test_install_hooks_drops_generated_copies_and_sets_the_path(monkeypatch, tmp_path):
	hooks_dir = tmp_path / "hooks"
	hooks_dir.mkdir()
	for name in dev_setup.HOOK_TYPES:
		(hooks_dir / name).write_text(f"#!/bin/sh\n{dev_setup.GENERATED}\n")
	calls = []
	monkeypatch.setattr(dev_setup, "default_hooks_dir", lambda root: hooks_dir)
	monkeypatch.setattr(dev_setup, "run", lambda cmd, root, check=True: calls.append(cmd))

	dev_setup.install_hooks(tmp_path)

	for name in dev_setup.HOOK_TYPES:
		assert not (hooks_dir / name).exists(), f"stale hook survived: {name}"
	assert calls == [["git", "config", "--local", "core.hooksPath", dev_setup.HOOKS_PATH]]


def test_install_hooks_keeps_a_hand_written_hook(monkeypatch, tmp_path):
	hooks_dir = tmp_path / "hooks"
	hooks_dir.mkdir()
	custom = hooks_dir / "pre-commit"
	custom.write_text("#!/bin/sh\n# my own hook\n")
	monkeypatch.setattr(dev_setup, "default_hooks_dir", lambda root: hooks_dir)
	monkeypatch.setattr(dev_setup, "run", lambda *a, **k: None)

	dev_setup.install_hooks(tmp_path)

	assert custom.read_text() == "#!/bin/sh\n# my own hook\n"


def test_check_mode_rejects_uninstalled_hooks(monkeypatch, tmp_path, capsys):
	monkeypatch.setattr(dev_setup, "venv_python", lambda root: tmp_path / "python")
	monkeypatch.setattr(dev_setup, "run", lambda *a, **k: fake_result())
	monkeypatch.setattr(dev_setup, "hooks_path", lambda root: None)

	assert dev_setup.check_mode(tmp_path) == 1
	assert "not installed" in capsys.readouterr().err


def test_check_mode_requires_executable_hooks(monkeypatch, tmp_path, capsys):
	monkeypatch.setattr(dev_setup, "venv_python", lambda root: tmp_path / "python")
	monkeypatch.setattr(dev_setup, "run", lambda *a, **k: fake_result())
	monkeypatch.setattr(dev_setup, "hooks_path", lambda root: dev_setup.HOOKS_PATH)
	(tmp_path / dev_setup.HOOKS_PATH).mkdir()

	assert dev_setup.check_mode(tmp_path) == 1
	assert "not executable" in capsys.readouterr().err


def test_check_mode_accepts_installed_hooks(monkeypatch, tmp_path):
	monkeypatch.setattr(dev_setup, "venv_python", lambda root: tmp_path / "python")
	monkeypatch.setattr(dev_setup, "run", lambda *a, **k: fake_result())
	monkeypatch.setattr(dev_setup, "hooks_path", lambda root: dev_setup.HOOKS_PATH)
	install_hooks_in(tmp_path)

	assert dev_setup.check_mode(tmp_path) == 0


def init_repo_with_hooks(tmp_path):
	repo = tmp_path / "repo"
	repo.mkdir()
	subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
	shutil.copytree(REPO / dev_setup.HOOKS_PATH, repo / dev_setup.HOOKS_PATH)
	return repo


@pytest.mark.skipif(
	os.name == "nt" or shutil.which("sh") is None,
	reason="the fake venv is a POSIX shell script",
)
def test_hook_body_hands_over_to_the_venv_pre_commit(tmp_path):
	repo = init_repo_with_hooks(tmp_path)
	venv_bin = repo / ".venv" / "bin"
	venv_bin.mkdir(parents=True)
	python = venv_bin / "python"
	python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
	python.chmod(0o755)

	result = subprocess.run(
		["sh", ".githooks/pre-commit"], cwd=repo, text=True, capture_output=True
	)

	assert result.returncode == 0, result.stderr
	argv = result.stdout.split()
	assert argv[:2] == ["-m", "pre_commit"]
	assert "hook-impl" in argv
	assert "--hook-type=pre-commit" in argv
	config = next(item for item in argv if item.startswith("--config="))
	assert Path(config.removeprefix("--config=")) == repo / ".pre-commit-config.yaml"


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")
def test_hook_body_explains_a_missing_venv(tmp_path):
	repo = init_repo_with_hooks(tmp_path)

	result = subprocess.run(["sh", ".githooks/pre-push"], cwd=repo, text=True, capture_output=True)

	assert result.returncode == 1
	assert "scripts/dev_setup.py" in result.stderr


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")
@pytest.mark.parametrize("hook", dev_setup.HOOK_TYPES)
def test_hook_body_clears_the_repository_git_exports(tmp_path, hook):
	"""In a linked worktree git runs hooks with GIT_DIR set to the real repository.

	If the tests inherit it, a `git init` in a temporary folder changes that repository.
	"""
	repo = init_repo_with_hooks(tmp_path)
	python = repo / ".venv" / "bin" / "python"
	python.parent.mkdir(parents=True)
	python.write_text('#!/bin/sh\necho "dir=$GIT_DIR tree=$GIT_WORK_TREE"\n')
	python.chmod(0o755)
	env = {**os.environ, "GIT_DIR": str(repo / ".git"), "GIT_WORK_TREE": str(repo)}

	result = subprocess.run(
		["sh", f".githooks/{hook}"], cwd=repo, env=env, text=True, capture_output=True
	)

	assert result.returncode == 0, result.stderr
	assert result.stdout.strip() == "dir= tree="
