"""SessionStart bootstrap must verify setup before the agent reads any code."""

from pathlib import Path

from scripts import dev_setup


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
