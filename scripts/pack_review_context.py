#!/usr/bin/env python3
"""Pack repository context files for the review bot's starting prompt.

Three subcommands:
  prepare    - identify Tier 0 (always-pinned: core docs + changed files) and
               Tier 1 (deterministic neighbor) files from a repo checkout;
               write candidates JSON.
  parse-rank - parse a flash ranker response (raw or fenced JSON) into paths.
  pack       - deduplicate Tier 0 (and optional ranked/Tier 1) paths; reject
               paths outside the repo or outside the tracked-file allowlist;
               truncate oversized files; pack into repo-context.md within a
               byte budget with a manifest clearly labeling provided files.
"""

import argparse
import ast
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
TIER1_CAP = 24
_GENERIC_NAMES = {"main", "run", "get", "set", "init", "test", "setup"}
_NOISY_EXT = {".pt", ".csv", ".xml", ".log", ".tmp"}
_NOISY_PREFIXES = ("node_modules/", ".git/")
_SECRET_LINE = re.compile(r"(?:sk-|gh[pousr]_|github_pat_|(?:KEY|TOKEN|SECRET|PASSWORD)\s*=)", re.I)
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
	out = _git(git_dir, "diff", "--name-status", "--no-renames", f"origin/{base_ref}...HEAD")
	added, deleted = [], []
	for line in out.strip().splitlines():
		if not line.strip():
			continue
		parts = line.split("\t")
		status = parts[0]
		if status[:1] in ("R", "C") and len(parts) >= 3:
			deleted.append(parts[1])
			path = parts[2]
		else:
			path = parts[-1]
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
	prefix = module_path.replace(".", "/")
	for candidate in (f"{prefix}.py", f"{prefix}/__init__.py"):
		if candidate in all_files:
			return candidate
	return None


def _file_neighbors(
	git_dir: str,
	path: str,
	added_set: set[str],
	all_set: set[str],
	dir_siblings: dict[str, list[str]],
) -> list[str]:
	"""Collect deterministic neighbor candidates for one changed Python file."""
	full = os.path.join(git_dir, path)
	if not os.path.isfile(full):
		return []
	with open(full, encoding="utf-8", errors="replace") as fh:
		source = fh.read()
	found: list[str] = []
	seen: set[str] = set()

	def add(candidate: str) -> None:
		norm = candidate.replace("\\", "/")
		if norm not in seen and norm not in added_set and norm in all_set:
			seen.add(norm)
			found.append(norm)

	for m in _IMPORT_RE.finditer(source):
		resolved = _resolve_import(m.group(1), all_set)
		if resolved:
			add(resolved)
	parent = path.rsplit("/", 1)[0] if "/" in path else ""
	if parent and not parent.startswith("tests"):
		for sibling in dir_siblings.get(parent, ()):
			add(sibling)
	stem = os.path.splitext(os.path.basename(path))[0]
	for match in globmod.glob(
		os.path.join(git_dir, "tests", "**", f"test_{stem}*.py"),
		recursive=True,
	):
		add(os.path.relpath(match, git_dir))
	for m in _TOPDEF_RE.finditer(source):
		name = m.group(1)
		if name.startswith("_") or len(name) <= 3 or name in _GENERIC_NAMES:
			continue
		try:
			hits = _git(git_dir, "grep", "-l", "-w", "--full-name", name)
		except (subprocess.CalledProcessError, OSError):
			continue
		for hit in hits.strip().splitlines():
			if hit and not _is_binary(hit):
				add(hit)
	return found


def _tier1(git_dir: str, added: list[str], all_files: list[str]) -> list[str]:
	"""Deterministic neighbor candidates: imports, siblings, tests, and callers."""
	all_set = set(all_files)
	added_set = set(added)
	dir_siblings: dict[str, list[str]] = {}
	for f in all_files:
		if f.endswith(".py") and "/" in f:
			parent = f.rsplit("/", 1)[0]
			dir_siblings.setdefault(parent, []).append(f)

	queues = [
		_file_neighbors(git_dir, path, added_set, all_set, dir_siblings)
		for path in added
		if path.endswith(".py")
	]
	candidates: list[str] = []
	seen: set[str] = set()
	idx = 0
	while len(candidates) < TIER1_CAP:
		progressed = False
		for queue in queues:
			if idx < len(queue):
				progressed = True
				path = queue[idx]
				if path not in seen:
					seen.add(path)
					candidates.append(path)
					if len(candidates) >= TIER1_CAP:
						break
		if not progressed:
			break
		idx += 1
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
	decoder = json.JSONDecoder()
	for index, char in enumerate(text):
		if char != "[":
			continue
		try:
			parsed, _ = decoder.raw_decode(text, index)
		except (ValueError, TypeError):
			continue
		if isinstance(parsed, list):
			paths = [item for item in parsed if isinstance(item, str)]
			if paths:
				return paths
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
	rel_posix = rel.replace("\\", "/")
	if rel_posix not in tier0 and allowlist is not None and rel_posix not in allowlist:
		return None
	root = os.path.realpath(git_dir)
	full = os.path.realpath(os.path.join(root, rel))
	if full != root and not full.startswith(root + os.sep):
		return None
	return full


def _is_noisy(path: str) -> bool:
	"""True for generated/data paths that should not be ranker candidates."""
	return path.startswith(_NOISY_PREFIXES) or os.path.splitext(path)[1].lower() in _NOISY_EXT


def _candidate_summary(git_dir: str, path: str) -> str:
	"""Return a compact, best-effort hint about a candidate file's contents."""
	full = os.path.join(git_dir, path)
	try:
		with open(full, encoding="utf-8", errors="replace") as fh:
			source = fh.read()
	except OSError:
		return ""
	parts: list[str] = []
	if path.endswith(".py"):
		try:
			tree = ast.parse(source)
			docstring = ast.get_docstring(tree) or ""
			if docstring:
				parts.append(docstring.strip().splitlines()[0][:80])
			names = [
				node.name
				for node in tree.body
				if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
				and not node.name.startswith("_")
			][:6]
			if names:
				parts.append("defs: " + ", ".join(names))
		except (SyntaxError, ValueError):
			names = re.findall(r"^(?:def|class)\s+(\w+)", source, re.MULTILINE)[:6]
			if names:
				parts.append("defs: " + ", ".join(names))
	else:
		for line in source.splitlines():
			text = line.strip()
			if not text or len(text) > 120 or _SECRET_LINE.search(text):
				continue
			if text.startswith(("#", "//", "<!--")):
				parts.append(text.lstrip("#/ <!->").strip()[:120])
				break
	return " - ".join(parts)[:120]


def cmd_prepare(args: argparse.Namespace) -> None:
	"""Identify Tier 0 and Tier 1 files; write candidates JSON."""
	git_dir = args.git_dir
	tier0_only = getattr(args, "tier0_only", False)
	try:
		added, _deleted = _changed_files(git_dir, args.base_ref)
	except (subprocess.CalledProcessError, OSError) as exc:
		print(f"prepare: warning: could not read changed files: {exc}", file=sys.stderr)
		added, _deleted = [], []
	t0_list = _tier0(git_dir, added)
	if tier0_only:
		result = {"tier0": t0_list, "tier1": [], "candidates": []}
		with open(args.output, "w") as fh:
			json.dump(result, fh, indent=2)
		print(f"prepare: {len(t0_list)} tier0, 0 tier1, 0 candidates")
		return
	try:
		all_files = [
			f for f in _git(git_dir, "ls-files").strip().splitlines() if f and not _is_binary(f)
		]
	except (subprocess.CalledProcessError, OSError) as exc:
		print(f"prepare: warning: git ls-files failed: {exc}", file=sys.stderr)
		all_files = []
	t1_list = _tier1(git_dir, added, all_files)
	t0, t1 = set(t0_list), set(t1_list)
	candidates = []
	for f in all_files:
		full = os.path.join(git_dir, f)
		size = os.path.getsize(full) if os.path.isfile(full) else 0
		tier = 0 if f in t0 else (1 if f in t1 else None)
		if tier is None and (_is_noisy(f) or size > LARGE_SKIP):
			continue
		candidates.append(
			{"path": f, "size": size, "tier": tier, "summary": _candidate_summary(git_dir, f)}
		)
	result = {"tier0": t0_list, "tier1": t1_list, "candidates": candidates}
	with open(args.output, "w") as fh:
		json.dump(result, fh, indent=2)
	print(f"prepare: {len(t0_list)} tier0, {len(t1_list)} tier1, {len(candidates)} candidates")


def _render_manifest(
	included_full: list[str],
	included_truncated: list[dict],
	skipped_large: list[str],
	rejected_paths: list[str],
	omitted: list[str],
	omitted_count: int,
	total: int,
	repo_cap: int,
) -> str:
	"""Describe what the packed context contains and what was dropped."""
	lines = ["# Repository context manifest\n"]
	lines.append(f"Total packed: {total} bytes (cap {repo_cap})\n")
	lines.append(
		f"\n## Already provided in full below (do NOT re-read with tools) ({len(included_full)})\n"
	)
	lines.extend(f"- {f}\n" for f in included_full)
	if included_truncated:
		lines.append(
			"\n## Partially provided below (truncated; only read past shown bytes if needed) "
			f"({len(included_truncated)})\n"
		)
		lines.extend(f"- {i['path']} ({i['bytes']} bytes)\n" for i in included_truncated)
	if skipped_large:
		lines.append(f"\n## Skipped large files ({len(skipped_large)})\n")
		lines.extend(f"- {f}\n" for f in skipped_large)
	if rejected_paths:
		lines.append(f"\n## Rejected unsafe or untracked paths ({len(rejected_paths)})\n")
		lines.extend(f"- {f}\n" for f in rejected_paths)
	lines.append(f"\n## Omitted files: {omitted_count}\n")
	lines.extend(f"- {f}\n" for f in omitted)
	return "".join(lines)


def pack_files(
	git_dir: str,
	tier0: list[str],
	ranked: list[str],
	tier1: list[str],
	output: str,
	*,
	repo_cap: int = 100_000,
	file_cap: int = 16_000,
	tier0_only: bool = False,
) -> dict[str, list[str]]:
	"""Deduplicate, truncate, and pack files into *output*; return manifest lists."""
	source_lists = tier0 if tier0_only else (tier0 + ranked + tier1)
	ordered: list[str] = []
	seen: set[str] = set()
	for path in source_lists:
		if path not in seen:
			seen.add(path)
			ordered.append(path)

	# LLM-returned paths are untrusted: validate every one against the tracked
	# file allowlist and realpath containment before reading it.
	allowlist = _tracked_files(git_dir)
	tier0_set = set(tier0)

	included_full: list[str] = []
	included_truncated: list[dict] = []
	skipped_large: list[str] = []
	omitted: list[str] = []
	rejected_paths: list[str] = []
	total = 0
	body_parts: list[str] = []

	for path in ordered:
		full = _validated_path(git_dir, path, allowlist, tier0_set)
		if full is None:
			rejected_paths.append(path)
			continue
		if not os.path.isfile(full) or _is_binary(path):
			continue
		size = os.path.getsize(full)
		if size > LARGE_SKIP:
			skipped_large.append(path)
			continue
		with open(full, encoding="utf-8", errors="replace") as fh:
			content = fh.read()
		truncated = len(content.encode("utf-8")) > file_cap
		if truncated:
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
		block = f"\n\n---\n## {path}\n\n```\n{content}\n```\n"
		block_bytes = len(block.encode("utf-8"))
		if total + block_bytes > repo_cap:
			omitted.append(path)
			continue
		if truncated:
			included_truncated.append({"path": path, "bytes": byte_count})
		else:
			included_full.append(path)
		body_parts.append(block)
		total += block_bytes

	if rejected_paths:
		print(
			f"pack: rejected {len(rejected_paths)} unsafe or untracked paths",
			file=sys.stderr,
		)
	unaccounted = (
		len(ordered)
		- len(included_full)
		- len(included_truncated)
		- len(skipped_large)
		- len(rejected_paths)
		- len(omitted)
	)
	omitted_count = len(omitted) + unaccounted
	manifest = _render_manifest(
		included_full,
		included_truncated,
		skipped_large,
		rejected_paths,
		omitted,
		omitted_count,
		total,
		repo_cap,
	)

	with open(output, "w") as fh:
		fh.write(manifest)
		fh.write("\n---\n")
		fh.write("".join(body_parts))
	print(
		f"pack: {len(included_full)} full, "
		f"{len(included_truncated)} truncated, "
		f"{omitted_count} omitted, {total} bytes"
	)
	return {
		"included_full": included_full,
		"included_truncated": [item["path"] for item in included_truncated],
		"omitted": omitted,
	}


def cmd_pack(args: argparse.Namespace) -> dict[str, list[str]]:
	"""CLI wrapper around ``pack_files``."""
	with open(args.candidates) as fh:
		data = json.load(fh)
	ranked: list[str] = []
	if getattr(args, "ranked", None) and os.path.isfile(args.ranked):
		with open(args.ranked) as fh:
			ranked = [line.strip() for line in fh if line.strip()]
	return pack_files(
		args.git_dir,
		data["tier0"],
		ranked,
		data["tier1"],
		args.output,
		repo_cap=args.repo_cap,
		file_cap=args.file_cap,
		tier0_only=getattr(args, "tier0_only", False),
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
	p.add_argument("--tier0-only", action="store_true", help="skip Tier 1 and summaries")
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
	p.add_argument("--tier0-only", action="store_true", help="pack only Tier 0 files")
	p.set_defaults(func=cmd_pack)

	args = parser.parse_args()
	args.func(args)


if __name__ == "__main__":
	main()
