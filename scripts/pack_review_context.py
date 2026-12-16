#!/usr/bin/env python3
"""Pack repository context files for the review bot's single review turn.

Three subcommands:
  prepare    - identify Tier 0 (always-pinned) and Tier 1 (deterministic
               neighbor) files from a repo checkout; write candidates JSON.
  parse-rank - parse a flash ranker response (raw or fenced JSON) into paths.
  pack       - deduplicate Tier 0, flash-ranked, and Tier 1 paths; reject paths
               outside the repo or outside the tracked-file allowlist; truncate
               oversized files; pack into repo-context.md within a byte budget.
"""

import argparse
import glob as globmod
import json
import os
import re
import subprocess
import sys

BINARY_EXT = {
	".png",
	".jpg",
	".jpeg",
	".gif",
	".webp",
	".svg",
	".ico",
	".pyc",
	".so",
	".o",
	".dylib",
	".dll",
	".zip",
	".tar",
	".gz",
	".bz2",
	".7z",
	".pkl",
	".parquet",
	".npy",
	".npz",
	".lock",
	".bin",
	".dat",
	".db",
	".sqlite",
	".jsonl",
	".pdf",
}
LARGE_SKIP = 200_000
_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([\w.]+)", re.MULTILINE)
_TOPDEF_RE = re.compile(r"^(?:def|class)\s+(\w+)", re.MULTILINE)


def _is_binary(path: str) -> bool:
	"""True if the file extension is a known binary/data format."""
	ext = os.path.splitext(path)[1].lower()
	return ext in BINARY_EXT or path.endswith(".egg-info")


def _git(git_dir: str, *args: str) -> str:
	"""Run a git command in *git_dir* and return stdout."""
	return subprocess.run(
		["git", "-C", git_dir, *args],
		capture_output=True,
		text=True,
		check=True,
	).stdout


def _changed_files(git_dir: str, base_ref: str) -> tuple[list[str], list[str]]:
	"""Return (added_or_modified, deleted) file lists from the PR diff."""
	out = _git(git_dir, "diff", "--name-status", f"origin/{base_ref}...HEAD")
	added, deleted = [], []
	for line in out.strip().splitlines():
		if not line.strip():
			continue
		status, _, path = line.partition("\t")
		if status.startswith("D"):
			deleted.append(path)
		elif not _is_binary(path):
			added.append(path)
	return added, deleted


def _tier0(git_dir: str, added: list[str]) -> list[str]:
	"""Always-pinned files: project rules plus every changed text file."""
	files = []
	for f in ("AGENTS.md", "tach.toml", ".github/pull_request_template.md"):
		if os.path.isfile(os.path.join(git_dir, f)):
			files.append(f)
	files.extend(added)
	return files


def _resolve_import(module_path: str, all_files: set[str]) -> str | None:
	"""Resolve a dotted import path to an in-repo .py file path."""
	parts = module_path.replace(".", "/").split("/")
	for candidate in (
		os.path.join(*parts) + ".py",
		os.path.join(*parts, "__init__.py"),
	):
		if candidate in all_files:
			return candidate
	return None


def _tier1(git_dir: str, added: list[str], all_files: list[str]) -> list[str]:
	"""Deterministic neighbor candidates: imports, tests, and callers."""
	all_set = set(all_files)
	candidates: list[str] = []
	seen: set[str] = set()

	def add(path: str) -> None:
		if path not in seen and path not in added and path in all_set:
			seen.add(path)
			candidates.append(path)

	for path in added:
		if not path.endswith(".py"):
			continue
		full = os.path.join(git_dir, path)
		if not os.path.isfile(full):
			continue
		with open(full, encoding="utf-8", errors="replace") as fh:
			source = fh.read()
		for m in _IMPORT_RE.finditer(source):
			resolved = _resolve_import(m.group(1), all_set)
			if resolved:
				add(resolved)
		stem = os.path.splitext(os.path.basename(path))[0]
		for match in globmod.glob(
			os.path.join(git_dir, "tests", "**", f"test_{stem}*.py"),
			recursive=True,
		):
			add(os.path.relpath(match, git_dir))
		for m in _TOPDEF_RE.finditer(source):
			name = m.group(1)
			if name.startswith("_"):
				continue
			try:
				hits = _git(git_dir, "grep", "-l", "-w", "--full-name", name)
			except (subprocess.CalledProcessError, OSError):
				continue
			for hit in hits.strip().splitlines():
				if hit and not _is_binary(hit):
					add(hit)
				if len(candidates) >= 15:
					break
		if len(candidates) >= 15:
			break
	return candidates


def parse_ranked_paths(raw_text: str) -> list[str]:
	"""Parse a flash ranker response into a list of repo-relative paths.

	Accepts raw JSON, JSON inside a Markdown code fence (with or without a
	language tag), and prose containing a single JSON array. Only string
	elements of a valid JSON list are returned; malformed input yields [].
	"""
	text = raw_text.strip()
	if text.startswith("```"):
		newline = text.find("\n")
		text = text[newline + 1 :] if newline != -1 else text[3:]
		closing = text.find("```")
		if closing != -1:
			text = text[:closing]
		text = text.strip()
	candidates = [text]
	# Fallback for prose around the array: take the first [...] substring.
	start, end = text.find("["), text.rfind("]")
	if start != -1 and end > start:
		candidates.append(text[start : end + 1])
	for candidate in candidates:
		try:
			parsed = json.loads(candidate)
		except (ValueError, TypeError):
			continue
		if isinstance(parsed, list):
			return [item for item in parsed if isinstance(item, str)]
	return []


def _tracked_files(git_dir: str) -> set[str] | None:
	"""Return tracked, non-binary paths, or None when git cannot list them."""
	try:
		out = _git(git_dir, "ls-files")
	except (subprocess.CalledProcessError, OSError):
		return None
	return {f for f in out.splitlines() if f and not _is_binary(f)}


def _validated_path(
	git_dir: str, path: str, allowlist: set[str] | None, tier0: set[str]
) -> str | None:
	"""Return the real path for a safe, allowed path, or None to drop it.

	A path must be repo-relative, normalized, inside the repo via realpath
	(so `../`, absolute paths and escaping symlinks are rejected), and either
	pinned in Tier 0 or present in the git ls-files allowlist. When git cannot
	provide that allowlist, the realpath containment check alone is enforced.
	"""
	if not path or os.path.isabs(path):
		return None
	rel = os.path.normpath(path)
	if rel == ".." or rel.startswith(".." + os.sep):
		return None
	if rel not in tier0 and allowlist is not None and rel not in allowlist:
		return None
	root = os.path.realpath(git_dir)
	full = os.path.realpath(os.path.join(root, rel))
	if full != root and not full.startswith(root + os.sep):
		return None
	return full


def cmd_prepare(args: argparse.Namespace) -> None:
	"""Identify Tier 0 and Tier 1 files; write candidates JSON."""
	git_dir = args.git_dir
	try:
		added, _deleted = _changed_files(git_dir, args.base_ref)
	except (subprocess.CalledProcessError, OSError) as exc:
		print(f"prepare: warning: could not read changed files: {exc}", file=sys.stderr)
		added, _deleted = [], []
	try:
		all_files = [
			f for f in _git(git_dir, "ls-files").strip().splitlines() if f and not _is_binary(f)
		]
	except (subprocess.CalledProcessError, OSError) as exc:
		print(f"prepare: warning: git ls-files failed: {exc}", file=sys.stderr)
		all_files = []
	t0_list = _tier0(git_dir, added)
	t1_list = _tier1(git_dir, added, all_files)
	t0, t1 = set(t0_list), set(t1_list)
	candidates = []
	for f in all_files:
		full = os.path.join(git_dir, f)
		size = os.path.getsize(full) if os.path.isfile(full) else 0
		tier = 0 if f in t0 else (1 if f in t1 else None)
		if tier is not None or size <= LARGE_SKIP:
			candidates.append({"path": f, "size": size, "tier": tier})
	result = {"tier0": t0_list, "tier1": t1_list, "candidates": candidates}
	with open(args.output, "w") as fh:
		json.dump(result, fh, indent=2)
	print(f"prepare: {len(t0_list)} tier0, {len(t1_list)} tier1, {len(candidates)} candidates")


def cmd_pack(args: argparse.Namespace) -> None:
	"""Deduplicate, truncate, and pack files into repo-context.md."""
	with open(args.candidates) as fh:
		data = json.load(fh)
	git_dir = args.git_dir
	tier0: list[str] = data["tier0"]
	tier1: list[str] = data["tier1"]
	ranked: list[str] = []
	if args.ranked and os.path.isfile(args.ranked):
		with open(args.ranked) as fh:
			ranked = [line.strip() for line in fh if line.strip()]

	ordered: list[str] = []
	seen: set[str] = set()
	for path in tier0 + ranked + tier1:
		if path not in seen:
			seen.add(path)
			ordered.append(path)

	# LLM-returned paths are untrusted: validate every one against the tracked
	# file allowlist and realpath containment before reading it.
	allowlist = _tracked_files(git_dir)
	tier0_set = set(tier0)

	repo_cap = args.repo_cap
	file_cap = args.file_cap
	included_full: list[str] = []
	included_truncated: list[dict] = []
	skipped_large: list[str] = []
	rejected = 0
	total = 0
	body_parts: list[str] = []

	for path in ordered:
		full = _validated_path(git_dir, path, allowlist, tier0_set)
		if full is None:
			rejected += 1
			continue
		if not os.path.isfile(full) or _is_binary(path):
			continue
		size = os.path.getsize(full)
		if size > LARGE_SKIP:
			skipped_large.append(path)
			continue
		with open(full, encoding="utf-8", errors="replace") as fh:
			content = fh.read()
		if len(content.encode("utf-8")) > file_cap:
			byte_count = 0
			kept: list[str] = []
			for line in content.splitlines(keepends=True):
				line_bytes = len(line.encode("utf-8"))
				if byte_count + line_bytes > file_cap:
					break
				kept.append(line)
				byte_count += line_bytes
			content = "".join(kept)
			content += f"\n[... truncated: showing first {byte_count} of {size} bytes ...]\n"
			included_truncated.append({"path": path, "bytes": byte_count})
		else:
			included_full.append(path)
		block = f"\n\n---\n## {path}\n\n```\n{content}\n```\n"
		block_bytes = len(block.encode("utf-8"))
		if total + block_bytes > repo_cap:
			break
		body_parts.append(block)
		total += block_bytes

	if rejected:
		print(f"pack: rejected {rejected} unsafe or untracked paths", file=sys.stderr)
	remaining = (
		len(ordered) - len(included_full) - len(included_truncated) - len(skipped_large) - rejected
	)

	manifest = ["# Repository context manifest\n"]
	manifest.append(f"Total packed: {total} bytes (cap {repo_cap})\n")
	manifest.append(f"\n## Included full files ({len(included_full)})\n")
	for f in included_full:
		manifest.append(f"- {f}\n")
	if included_truncated:
		manifest.append(f"\n## Included truncated files ({len(included_truncated)})\n")
		for item in included_truncated:
			manifest.append(f"- {item['path']} ({item['bytes']} bytes)\n")
	if skipped_large:
		manifest.append(f"\n## Skipped large files ({len(skipped_large)})\n")
		for f in skipped_large:
			manifest.append(f"- {f}\n")
	manifest.append(f"\n## Omitted files: {remaining}\n")

	with open(args.output, "w") as fh:
		fh.write("".join(manifest))
		fh.write("\n---\n")
		fh.write("".join(body_parts))
	print(
		f"pack: {len(included_full)} full, "
		f"{len(included_truncated)} truncated, "
		f"{remaining} omitted, {total} bytes"
	)


def cmd_parse_rank(args: argparse.Namespace) -> None:
	"""Write the parsed flash paths from stdin to stdout, one per line."""
	for path in parse_ranked_paths(sys.stdin.read()):
		print(path)


def main() -> None:
	"""Entry point for the CLI."""
	parser = argparse.ArgumentParser(description=__doc__)
	sub = parser.add_subparsers(dest="command", required=True)

	p = sub.add_parser("prepare")
	p.add_argument("--git-dir", required=True)
	p.add_argument("--base-ref", required=True)
	p.add_argument("--output", required=True)
	p.set_defaults(func=cmd_prepare)

	p = sub.add_parser("parse-rank", help="parse flash JSON (raw or fenced) into paths")
	p.set_defaults(func=cmd_parse_rank)

	p = sub.add_parser("pack")
	p.add_argument("--git-dir", required=True)
	p.add_argument("--candidates", required=True)
	p.add_argument("--ranked", default=None)
	p.add_argument("--output", required=True)
	p.add_argument("--repo-cap", type=int, default=100_000)
	p.add_argument("--file-cap", type=int, default=16_000)
	p.set_defaults(func=cmd_pack)

	args = parser.parse_args()
	args.func(args)


if __name__ == "__main__":
	main()
