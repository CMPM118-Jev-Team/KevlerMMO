#!/usr/bin/env python3
"""Print the live state of the repository in one compact digest.

A fresh session otherwise opens with `ls`, `git log`, `find` and `cat
README.md`, which cost thousands of tokens and rediscover the same facts. This
prints the parts that change — branch, dirty files, recent commits, newest run
artifacts — plus the "In flight" lines from `docs/NOTES.md`, in one call.

    python scripts/orient.py

Standard library only, reads but never writes. The two helpers are pure so the
fast tests can cover them without touching the repository.
"""

import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTES = REPO_ROOT / "docs" / "NOTES.md"
RUNS = REPO_ROOT / "runs"
RECENT_COMMITS = 5
RECENT_RUNS = 5
DIRTY_LIMIT = 10
GIT_TIMEOUT = 10


def git(*args: str) -> str:
	"""Run one git command in the repository and return its stripped output."""
	try:
		result = subprocess.run(
			["git", *args],
			cwd=REPO_ROOT,
			capture_output=True,
			text=True,
			timeout=GIT_TIMEOUT,
		)
	except (OSError, subprocess.TimeoutExpired):
		return ""
	return result.stdout.strip()


def in_flight(text: str) -> list[str]:
	"""The bullets under `## In flight`, with wrapped continuation lines joined."""
	lines: list[str] = []
	inside = False
	open_bullet = False
	for line in text.splitlines():
		if line.startswith("## "):
			inside = line.strip().lower() == "## in flight"
			open_bullet = False
			continue
		if not inside:
			continue
		if line.startswith("- "):
			lines.append(line[2:].strip())
			open_bullet = True
		elif open_bullet and line.startswith("  ") and line.strip():
			lines[-1] = f"{lines[-1]} {line.strip()}"
		elif not line.strip():
			open_bullet = False
	return lines


def newest(paths: Iterable[Path], limit: int) -> list[Path]:
	"""The `limit` newest files among `paths`, newest first; directories are skipped."""
	files = [path for path in paths if path.is_file()]
	files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
	return files[:limit]


def status_line(line: str) -> str:
	"""One `git status --short` line as `XY path`, so the listing stays aligned."""
	return f"{line[:2]} {line[3:]}".rstrip()


def main() -> int:
	"""Print the digest and return the process exit code."""
	branch = git("rev-parse", "--abbrev-ref", "HEAD") or "unknown"
	dirty = [line for line in git("status", "--short").splitlines() if line.strip()]
	print(f"branch: {branch}   dirty: {len(dirty)} file(s)")
	for line in dirty[:DIRTY_LIMIT]:
		print(f"  {status_line(line)}")
	if len(dirty) > DIRTY_LIMIT:
		print(f"  ... {len(dirty) - DIRTY_LIMIT} more")

	print("\nrecent commits:")
	for line in git("log", f"-{RECENT_COMMITS}", "--oneline").splitlines():
		print(f"  {line}")

	if NOTES.is_file():
		print("\nwork in flight (docs/NOTES.md):")
		for line in in_flight(NOTES.read_text(encoding="utf-8")) or ["(none recorded)"]:
			print(f"  - {line}")

	if RUNS.is_dir():
		print("\nnewest run artifacts:")
		for path in newest(RUNS.glob("*"), RECENT_RUNS):
			print(f"  {path.name}   {path.stat().st_size / 1_048_576:.1f} MB")

	print("\nnext: docs/NOTES.md for traps, docs/ARCHITECTURE.md for the module map")
	return 0


if __name__ == "__main__":
	sys.exit(main())
