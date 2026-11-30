#!/usr/bin/env python3
"""Reject diffs a human cannot review in one sitting.

Stdlib only. Modes:
    python scripts/diff_budget.py              # tracked + untracked changes vs HEAD
    python scripts/diff_budget.py --staged     # staged changes only (pre-commit)
    git show --numstat --format= SHA | python scripts/diff_budget.py --from-numstat
    python scripts/diff_budget.py --claude-gate  # Claude PreToolUse JSON hook

The check warns by default so a human can accept an exception. `--hard` fails
instead; the Claude hook is hard. DIFF_BUDGET_LIFT=1 lifts the hook as well and
is for the human's own shell only.
"""

import argparse
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

MAX_CHANGED_LINES = 400
MAX_FILES = 12
MAX_FILE_LINES = 250


def repo_root():
	out = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
	return Path(out)


def parse_numstat(text):
	"""Map path -> (added, deleted) from `git diff --numstat` output."""
	stats = {}
	for line in text.splitlines():
		parts = line.split("\t", 2)
		if len(parts) != 3:
			continue
		added, deleted, path = parts
		stats[path] = (
			0 if added == "-" else int(added),
			0 if deleted == "-" else int(deleted),
		)
	return stats


def git_text(root, *args):
	return subprocess.check_output(
		["git", "-c", "core.quotepath=false", *args], cwd=root, text=True
	)


def working_tree_stats(root, staged=False):
	"""Collect change counts for tracked and (unless staged) untracked files."""
	if staged:
		return parse_numstat(git_text(root, "diff", "--cached", "--numstat", "--no-renames"))
	stats = parse_numstat(git_text(root, "diff", "HEAD", "--numstat", "--no-renames"))
	for raw in git_text(root, "ls-files", "--others", "--exclude-standard", "-z").split("\0"):
		if not raw:
			continue
		try:
			added = (root / raw).read_bytes().count(b"\n")
		except OSError:
			added = 0
		stats.setdefault(raw, (added, 0))
	return stats


def violations(
	stats, max_lines=MAX_CHANGED_LINES, max_files=MAX_FILES, max_file_lines=MAX_FILE_LINES
):
	"""Return human-readable violations; empty means the diff is reviewable."""
	problems = []
	total = sum(a + d for a, d in stats.values())
	if len(stats) > max_files:
		problems.append(f"{len(stats)} files changed, limit is {max_files}")
	if total > max_lines:
		problems.append(f"{total} lines changed, limit is {max_lines}")
	for path, (added, deleted) in sorted(stats.items()):
		if added + deleted > max_file_lines:
			problems.append(f"{path}: {added + deleted} lines changed, limit is {max_file_lines}")
	return problems


def report(stats, problems, label="FAIL"):
	total = sum(a + d for a, d in stats.values())
	lines = [f"diff budget: {total} lines across {len(stats)} files"]
	lines.extend(f"  {label}: {problem}" for problem in problems)
	if problems:
		if label == "FAIL":
			lines.append(
				"Split the work, or have the human set DIFF_BUDGET_LIFT=1 "
				"and note the exception in the PR brief."
			)
		else:
			lines.append(
				"A human may proceed; record the exception in the PR brief. Agents must stop."
			)
	return "\n".join(lines)


def is_lifted():
	return os.environ.get("DIFF_BUDGET_LIFT") == "1"


def gate_decision(payload, root):
	"""Claude PreToolUse hook: deny an edit that would cross the budget."""
	tool = payload.get("tool_name")
	inp = payload.get("tool_input") or {}
	if tool not in ("Edit", "Write") or is_lifted():
		return None
	path = inp.get("file_path", "")
	with contextlib.suppress(ValueError, OSError):
		path = str(Path(path).resolve().relative_to(Path(root).resolve()))
	added = len(str(inp.get("content" if tool == "Write" else "new_string", "")).splitlines())
	deleted = 0 if tool == "Write" else len(str(inp.get("old_string", "")).splitlines())
	if deleted >= added:  # an edit that shrinks a file cannot worsen the budget
		return None
	stats = working_tree_stats(root)
	prior_added, prior_deleted = stats.get(path, (0, 0))
	stats[path] = (prior_added + added, prior_deleted + deleted)
	problems = violations(stats)
	if not problems:
		return None
	reason = (
		"Diff budget exceeded: "
		+ "; ".join(problems)
		+ ". Split the work or ask the human to lift the gate."
	)
	return {
		"hookSpecificOutput": {
			"hookEventName": "PreToolUse",
			"permissionDecision": "deny",
			"permissionDecisionReason": reason,
		}
	}


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--staged", action="store_true", help="check staged changes only")
	parser.add_argument("--from-numstat", action="store_true", help="read numstat from stdin")
	parser.add_argument("--claude-gate", action="store_true", help="Claude PreToolUse JSON hook")
	parser.add_argument("--hard", action="store_true", help="fail instead of warn")
	args = parser.parse_args(argv)
	if args.claude_gate:
		decision = gate_decision(json.load(sys.stdin), repo_root())
		if decision:
			print(json.dumps(decision))
		return 0
	if args.from_numstat:
		stats = parse_numstat(sys.stdin.read())
	else:
		stats = working_tree_stats(repo_root(), staged=args.staged)
	problems = violations(stats)
	if problems:
		strict = args.hard and not is_lifted()
		label = "FAIL" if strict else "WARNING"
		print(report(stats, problems, label), file=sys.stderr)
		return 1 if strict else 0
	if stats:
		print(report(stats, []))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
