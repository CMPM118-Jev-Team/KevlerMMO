"""Pack repository context for the review bot's Stage 2 turn."""

import argparse
import json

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
