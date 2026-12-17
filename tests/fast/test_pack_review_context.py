"""Pack repository context for the review bot's single review turn."""

import argparse
import json
import subprocess

from scripts import pack_review_context as prc


def _ns(**kwargs):
	return argparse.Namespace(**kwargs)


def test_is_binary_flags_known_extensions():
	assert prc._is_binary("foo.png")
	assert prc._is_binary("foo.pkl")
	assert prc._is_binary("foo.lock")
	assert prc._is_binary("foo.jsonl")
	assert not prc._is_binary("foo.py")
	assert not prc._is_binary("foo.md")
	assert not prc._is_binary("foo.toml")


def test_resolve_import_finds_in_repo_py():
	all_files = {
		"llm_harness/policy.py",
		"llm_harness/__init__.py",
	}
	assert prc._resolve_import("llm_harness.policy", all_files) == "llm_harness/policy.py"
	assert prc._resolve_import("llm_harness", all_files) == "llm_harness/__init__.py"
	assert prc._resolve_import("nonexistent", all_files) is None


def test_pack_truncates_oversized_file(tmp_path):
	big = tmp_path / "big.py"
	big.write_text("line_one\n" * 5000)
	candidates = {
		"tier0": ["big.py"],
		"tier1": [],
		"candidates": [],
	}
	cand_path = tmp_path / "candidates.json"
	cand_path.write_text(json.dumps(candidates))
	out_path = tmp_path / "repo-context.md"
	prc.cmd_pack(
		_ns(
			git_dir=str(tmp_path),
			candidates=str(cand_path),
			ranked=None,
			output=str(out_path),
			repo_cap=100_000,
			file_cap=100,
		)
	)
	content = out_path.read_text()
	assert "truncated" in content
	assert "big.py" in content


def test_pack_respects_repo_cap(tmp_path):
	for i in range(5):
		(tmp_path / f"f{i}.py").write_text(f"# file {i}\n" * 200)
	candidates = {
		"tier0": [f"f{i}.py" for i in range(5)],
		"tier1": [],
		"candidates": [],
	}
	cand_path = tmp_path / "candidates.json"
	cand_path.write_text(json.dumps(candidates))
	out_path = tmp_path / "repo-context.md"
	prc.cmd_pack(
		_ns(
			git_dir=str(tmp_path),
			candidates=str(cand_path),
			ranked=None,
			output=str(out_path),
			repo_cap=2000,
			file_cap=16_000,
		)
	)
	content = out_path.read_text()
	assert "f0.py" in content
	assert "Omitted files:" in content


def test_pack_uses_ranked_order(tmp_path):
	for name in ("a.py", "b.py", "c.py"):
		(tmp_path / name).write_text(f"# {name}\n")
	candidates = {
		"tier0": ["a.py"],
		"tier1": ["c.py"],
		"candidates": [],
	}
	cand_path = tmp_path / "candidates.json"
	cand_path.write_text(json.dumps(candidates))
	ranked_path = tmp_path / "ranked.txt"
	ranked_path.write_text("b.py\nc.py\n")
	out_path = tmp_path / "repo-context.md"
	prc.cmd_pack(
		_ns(
			git_dir=str(tmp_path),
			candidates=str(cand_path),
			ranked=str(ranked_path),
			output=str(out_path),
			repo_cap=100_000,
			file_cap=16_000,
		)
	)
	content = out_path.read_text()
	pos_a = content.index("## a.py")
	pos_b = content.index("## b.py")
	pos_c = content.index("## c.py")
	assert pos_a < pos_b < pos_c


def test_pack_failopen_without_ranked(tmp_path):
	(tmp_path / "a.py").write_text("# a\n")
	(tmp_path / "b.py").write_text("# b\n")
	candidates = {
		"tier0": ["a.py"],
		"tier1": ["b.py"],
		"candidates": [],
	}
	cand_path = tmp_path / "candidates.json"
	cand_path.write_text(json.dumps(candidates))
	out_path = tmp_path / "repo-context.md"
	prc.cmd_pack(
		_ns(
			git_dir=str(tmp_path),
			candidates=str(cand_path),
			ranked=None,
			output=str(out_path),
			repo_cap=100_000,
			file_cap=16_000,
		)
	)
	content = out_path.read_text()
	assert "a.py" in content
	assert "b.py" in content


def test_pack_remaining_subtracts_skipped_large(tmp_path):
	(tmp_path / "big.py").write_text("x" * 201_000)
	(tmp_path / "small.py").write_text("# small\n")
	candidates = {
		"tier0": ["big.py", "small.py"],
		"tier1": [],
		"candidates": [],
	}
	cand_path = tmp_path / "candidates.json"
	cand_path.write_text(json.dumps(candidates))
	out_path = tmp_path / "repo-context.md"
	prc.cmd_pack(
		_ns(
			git_dir=str(tmp_path),
			candidates=str(cand_path),
			ranked=None,
			output=str(out_path),
			repo_cap=100_000,
			file_cap=16_000,
		)
	)
	content = out_path.read_text()
	assert "Skipped large files (1)" in content
	assert "Omitted files: 0" in content


def test_prepare_identifies_tier0_and_tier1(tmp_path, monkeypatch):
	(tmp_path / "AGENTS.md").write_text("# rules\n")
	(tmp_path / "tach.toml").write_text('source_roots = ["."]\n')
	src_dir = tmp_path / "llm_harness"
	src_dir.mkdir()
	(src_dir / "policy.py").write_text(
		"from llm_harness.constants import DIRECTIONS\n\nclass MyPolicy:\n    pass\n"
	)
	(src_dir / "constants.py").write_text("DIRECTIONS = []\n")
	test_dir = tmp_path / "tests" / "fast"
	test_dir.mkdir(parents=True)
	(test_dir / "test_policy.py").write_text("def test_policy():\n    pass\n")

	all_files = [
		"AGENTS.md",
		"tach.toml",
		"llm_harness/policy.py",
		"llm_harness/constants.py",
		"tests/fast/test_policy.py",
	]

	def mock_git(git_dir, *args):
		if args == ("ls-files",):
			return "\n".join(all_files) + "\n"
		if args[0] == "diff" and args[1] == "--name-status":
			return "M\tllm_harness/policy.py\n"
		if args[0] == "grep":
			return ""
		return ""

	monkeypatch.setattr(prc, "_git", mock_git)

	out_path = tmp_path / "candidates.json"
	prc.cmd_prepare(
		_ns(
			git_dir=str(tmp_path),
			base_ref="main",
			output=str(out_path),
		)
	)
	data = json.loads(out_path.read_text())
	assert "AGENTS.md" in data["tier0"]
	assert "tach.toml" in data["tier0"]
	assert "llm_harness/policy.py" in data["tier0"]
	assert "llm_harness/constants.py" in data["tier1"]
	assert "tests/fast/test_policy.py" in data["tier1"]


def test_prepare_failopen_on_git_error(tmp_path, monkeypatch):
	"""A broken git command must not abort context preparation."""
	(tmp_path / "AGENTS.md").write_text("# rules\n")

	def boom(git_dir, *args):
		raise subprocess.CalledProcessError(1, list(args))

	monkeypatch.setattr(prc, "_git", boom)
	out_path = tmp_path / "candidates.json"
	prc.cmd_prepare(_ns(git_dir=str(tmp_path), base_ref="main", output=str(out_path)))
	data = json.loads(out_path.read_text())
	assert "AGENTS.md" in data["tier0"]
	assert data["tier1"] == []
	assert data["candidates"] == []


def test_parse_ranked_paths_accepts_raw_and_fenced_json():
	assert prc.parse_ranked_paths('["a.py", "b.py"]') == ["a.py", "b.py"]
	assert prc.parse_ranked_paths('```json\n["a.py", "b.py"]\n```') == ["a.py", "b.py"]
	assert prc.parse_ranked_paths('```\n["a.py"]\n```') == ["a.py"]


def test_parse_ranked_paths_handles_prose_and_filters_non_strings():
	assert prc.parse_ranked_paths('Sure: ["a.py", "b.py"] thanks') == ["a.py", "b.py"]
	assert prc.parse_ranked_paths(
		'Here you go:\n```json\n["a.py", "b.py"]\n```\nHope that helps.'
	) == ["a.py", "b.py"]
	assert prc.parse_ranked_paths('["a.py", 7, null, "b.py"]') == ["a.py", "b.py"]


def test_parse_ranked_paths_rejects_malformed_input():
	assert prc.parse_ranked_paths("not json at all") == []
	assert prc.parse_ranked_paths('{"path": "a.py"}') == []
	assert prc.parse_ranked_paths("") == []


def test_pack_rejects_unsafe_and_untracked_paths(tmp_path, monkeypatch):
	"""Ranker output cannot escape the repo or read untracked files."""
	(tmp_path / "safe.py").write_text("# safe\n")
	outside = tmp_path.parent / "outside-secret.txt"
	outside.write_text("do-not-read\n")
	candidates = {"tier0": [], "tier1": [], "candidates": []}
	cand_path = tmp_path / "candidates.json"
	cand_path.write_text(json.dumps(candidates))
	ranked_path = tmp_path / "ranked.txt"
	ranked_path.write_text(f"../etc/passwd\n{outside}\nuntracked.py\nsafe.py\n")
	monkeypatch.setattr(prc, "_tracked_files", lambda git_dir: {"safe.py"})
	out_path = tmp_path / "repo-context.md"
	prc.cmd_pack(
		_ns(
			git_dir=str(tmp_path),
			candidates=str(cand_path),
			ranked=str(ranked_path),
			output=str(out_path),
			repo_cap=100_000,
			file_cap=16_000,
		)
	)
	content = out_path.read_text()
	assert "## safe.py" in content
	assert "Rejected unsafe or untracked paths (3)" in content
	assert "- ../etc/passwd" in content
	assert "- untracked.py" in content
	assert f"- {outside}" in content
	assert "## untracked.py" not in content
	assert "do-not-read" not in content


def test_pack_cap_exceeded_file_is_omitted_not_included(tmp_path):
	(tmp_path / "a.py").write_text("# a\n")
	(tmp_path / "b.py").write_text("# b\n" * 1000)
	candidates = {"tier0": ["a.py", "b.py"], "tier1": [], "candidates": []}
	cand_path = tmp_path / "candidates.json"
	cand_path.write_text(json.dumps(candidates))
	out_path = tmp_path / "repo-context.md"
	prc.cmd_pack(
		_ns(
			git_dir=str(tmp_path),
			candidates=str(cand_path),
			ranked=None,
			output=str(out_path),
			repo_cap=100,
			file_cap=16_000,
		)
	)
	content = out_path.read_text()
	assert "## a.py" in content
	assert "## b.py" not in content
	assert "Omitted files: 1" in content
	assert "- b.py" in content


def test_prepare_handles_renamed_files(tmp_path, monkeypatch):
	(tmp_path / "new.py").write_text("# new\n")

	def mock_git(git_dir, *args):
		if args == ("ls-files",):
			return "new.py\n"
		if args[0] == "diff" and args[1] == "--name-status":
			return "R100\told.py\tnew.py\n"
		return ""

	monkeypatch.setattr(prc, "_git", mock_git)
	out_path = tmp_path / "candidates.json"
	prc.cmd_prepare(_ns(git_dir=str(tmp_path), base_ref="main", output=str(out_path)))
	data = json.loads(out_path.read_text())
	assert "new.py" in data["tier0"]
	assert "old.py" not in data["tier0"]


def test_parse_ranked_paths_ignores_brackets_in_prose():
	text = '[note] Sure, here it is: ["a.py", "b.py"] [end]'
	assert prc.parse_ranked_paths(text) == ["a.py", "b.py"]


def test_tier1_never_exceeds_cap(tmp_path, monkeypatch):
	(tmp_path / "mod.py").write_text("".join(f"def symbol{i}(): pass\n" for i in range(25)))
	all_files = ["mod.py", *(f"c{i}.py" for i in range(30))]
	for name in all_files[1:]:
		(tmp_path / name).write_text("# c\n")

	def mock_git(git_dir, *args):
		if args[0] == "grep":
			return "\n".join(all_files[1:])
		return ""

	monkeypatch.setattr(prc, "_git", mock_git)
	out_path = tmp_path / "candidates.json"
	prc.cmd_prepare(_ns(git_dir=str(tmp_path), base_ref="main", output=str(out_path)))
	data = json.loads(out_path.read_text())
	assert len(data["tier1"]) <= prc.TIER1_CAP


def test_prepare_adds_candidate_summaries(tmp_path, monkeypatch):
	(tmp_path / "mod.py").write_text('"""Module doc."""\n\ndef build_plan_menu(): pass\n')
	(tmp_path / "config.yml").write_text("# Config heading\nkey: value\n")
	all_files = ["mod.py", "config.yml"]

	def mock_git(git_dir, *args):
		if args == ("ls-files",):
			return "\n".join(all_files) + "\n"
		if args[0] == "diff":
			return "M\tmod.py\n"
		return ""

	monkeypatch.setattr(prc, "_git", mock_git)
	out_path = tmp_path / "candidates.json"
	prc.cmd_prepare(_ns(git_dir=str(tmp_path), base_ref="main", output=str(out_path)))
	data = json.loads(out_path.read_text())
	summaries = {item["path"]: item["summary"] for item in data["candidates"]}
	assert "Module doc." in summaries["mod.py"]
	assert "build_plan_menu" in summaries["mod.py"]
	assert "Config heading" in summaries["config.yml"]


def test_prepare_tier0_only_skips_tier1_ls_files_and_summaries(tmp_path, monkeypatch):
	(tmp_path / "a.py").write_text("# a\n")

	def mock_git(git_dir, *args):
		if args[0] == "diff":
			return "M\ta.py\n"
		raise AssertionError(f"unexpected git call: {args}")

	def fail(*args, **kwargs):
		raise AssertionError("tier0-only prepare must not compute tier1 or summaries")

	monkeypatch.setattr(prc, "_git", mock_git)
	monkeypatch.setattr(prc, "_tier1", fail)
	monkeypatch.setattr(prc, "_candidate_summary", fail)
	out_path = tmp_path / "candidates.json"
	prc.cmd_prepare(
		_ns(git_dir=str(tmp_path), base_ref="main", output=str(out_path), tier0_only=True)
	)
	data = json.loads(out_path.read_text())
	assert data["tier0"] == ["a.py"]
	assert data["tier1"] == []
	assert data["candidates"] == []


def test_pack_files_tier0_only_excludes_ranked_and_tier1(tmp_path):
	(tmp_path / "a.py").write_text("# a\n")
	(tmp_path / "b.py").write_text("# b\n")
	(tmp_path / "c.py").write_text("# c\n")
	out_path = tmp_path / "repo-context.md"
	result = prc.pack_files(
		str(tmp_path),
		["a.py"],
		["b.py"],
		["c.py"],
		str(out_path),
		tier0_only=True,
	)
	content = out_path.read_text()
	assert "## a.py" in content
	assert "## b.py" not in content
	assert "## c.py" not in content
	assert result["included_full"] == ["a.py"]
