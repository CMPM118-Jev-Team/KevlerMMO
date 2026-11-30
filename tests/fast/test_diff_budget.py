"""The diff budget is the enforcer for the 'reviewable commits' rule."""

from io import StringIO

from scripts.diff_budget import (
	MAX_CHANGED_LINES,
	gate_decision,
	main,
	parse_numstat,
	report,
	violations,
)


def test_parse_numstat_handles_binary_and_paths_with_spaces():
	stats = parse_numstat("3\t1\tdir/a b.py\n-\t-\tmap.bin\n")
	assert stats == {"dir/a b.py": (3, 1), "map.bin": (0, 0)}


def test_clean_diff_has_no_violations():
	assert violations({}) == []
	assert violations({"a.py": (MAX_CHANGED_LINES // 2, 0)}) == []


def test_each_limit_is_enforced():
	assert any("lines changed, limit is 400" in p for p in violations({"a.py": (401, 0)}))
	many = {f"f{i}.py": (1, 0) for i in range(13)}
	assert any("files changed, limit is 12" in p for p in violations(many))
	assert any("a.py: 251 lines changed" in p for p in violations({"a.py": (251, 0)}))


def test_report_names_the_fix_only_on_failure():
	text = report({"a.py": (500, 0)}, ["500 lines changed, limit is 400"])
	assert "FAIL: 500 lines changed" in text
	assert "Split the work" in text
	ok = report({"a.py": (10, 0)}, [])
	assert "FAIL" not in ok
	assert "Split the work" not in ok
	warn = report({"a.py": (500, 0)}, ["500 lines changed, limit is 400"], "WARNING")
	assert "A human may proceed" in warn


def test_default_mode_warns_but_passes(monkeypatch, capsys):
	monkeypatch.delenv("DIFF_BUDGET_LIFT", raising=False)
	monkeypatch.setattr("sys.stdin", StringIO("2000\t0\thuge.py\n"))
	assert main(["--from-numstat"]) == 0
	assert "WARNING: 2000 lines changed" in capsys.readouterr().err


def test_hard_mode_fails_on_a_large_diff(monkeypatch, capsys):
	monkeypatch.delenv("DIFF_BUDGET_LIFT", raising=False)
	monkeypatch.setattr("sys.stdin", StringIO("2000\t0\thuge.py\n"))
	assert main(["--from-numstat", "--hard"]) == 1
	assert "FAIL: 2000 lines changed" in capsys.readouterr().err


def test_human_lift_warns_but_passes(monkeypatch, capsys):
	monkeypatch.setenv("DIFF_BUDGET_LIFT", "1")
	monkeypatch.setattr("sys.stdin", StringIO("900\t0\thuge.py\n"))
	assert main(["--from-numstat", "--hard"]) == 0
	assert "WARNING: 900 lines changed" in capsys.readouterr().err


def test_claude_gate_denies_an_edit_over_budget(tmp_path, monkeypatch):
	monkeypatch.delenv("DIFF_BUDGET_LIFT", raising=False)
	monkeypatch.setattr("scripts.diff_budget.working_tree_stats", lambda root: {})
	payload = {
		"tool_name": "Write",
		"tool_input": {"file_path": str(tmp_path / "x.py"), "content": "x\n" * 300},
	}
	decision = gate_decision(payload, tmp_path)
	assert decision["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_claude_gate_allows_a_shrinking_edit(tmp_path, monkeypatch):
	monkeypatch.delenv("DIFF_BUDGET_LIFT", raising=False)
	payload = {
		"tool_name": "Edit",
		"tool_input": {
			"file_path": str(tmp_path / "x.py"),
			"old_string": "x\n" * 400,
			"new_string": "y\n",
		},
	}
	assert gate_decision(payload, tmp_path) is None


def test_claude_gate_allows_after_human_lift(tmp_path, monkeypatch):
	monkeypatch.setenv("DIFF_BUDGET_LIFT", "1")
	payload = {
		"tool_name": "Write",
		"tool_input": {"file_path": str(tmp_path / "x.py"), "content": "x\n" * 300},
	}
	assert gate_decision(payload, tmp_path) is None
