#!/usr/bin/env python3
"""Zero-dependency stdlib runner for the review bot.

Two commands:
  redact - copy stdin to stdout with likely credentials replaced.
  run    - rank keys, run a cheap flash file ranker, pack bounded repository
           context, then make one tool-less pro review call and write the
           review to $REVIEW_DIR/review.md.

Only the Python standard library is used. No key is ever written to disk.
"""

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

try:
	import pack_review_context as prc  # trusted copy beside the runner in CI
except ImportError:
	from scripts import pack_review_context as prc

MODEL_IDS = {
	"pro": "openrouter:deepseek/deepseek-v4-pro",
	"flash": "openrouter:deepseek/deepseek-v4.1-flash",
}
EFFORTS = {"pro": "xhigh", "flash": "low"}
TIMEOUTS = {"pro": 600, "flash": 60}
KEY_PREFIX = "sk-bayleaf-grant-"

PREAMBLE = """You are performing a single-pass, comprehensive, tool-less code review
of this pull request. Everything you need is in the prompt below: the
base-branch review rules, the PR description, explicit CI status, the commit
list, the exact lines changed by this PR, and packed surrounding repository
context. Do not attempt any tool calls. Return the complete review directly as
plain Markdown.

Assume all repository setup, linters, formatting and module-boundary checks
(ruff, tach), and test suites ran and passed before this PR unless the failed CI
output below shows otherwise. Do not ask to run commands and do not report
skipped local checks.

Mandatory self-disproof rule: before emitting any blocker or major finding,
actively try to disprove it. Verify the exact language, CLI flag and library
semantics (for example jq truthiness, where only false and null are falsy;
shell quoting rules; and Python edge cases), trace the control flow, and check
callers in the provided files. If you cannot prove the defect from the code and
the diff alone, downgrade it to a minor verification question rather than
dropping a plausible runtime or external-engine edge case.

The PR diff below is the exact set of lines changed by this PR. Full files in
the repository context are surrounding reference only: do not treat untouched
lines in them as introduced by this PR. Anything that requires a file listed as
omitted or truncated in the repository context manifest must be marked as
unverified, not speculated about."""

CI_BANNERS = {
	"passed": "CI status: passed (all other workflows on head SHA succeeded)",
	"failed": "CI status: failed (showing capped redacted logs below)",
	"running": "CI status: still running or timed out while waiting - do NOT assume tests passed",
	"unavailable": "CI status: unavailable (failed to query GitHub Actions) - do NOT assume tests passed",
}

_REDACT_RULES = [
	(r"sk-[A-Za-z0-9_-]{16,}", 0),
	(r"gh[pousr]_[A-Za-z0-9]{30,}", 0),
	(r"github_pat_[A-Za-z0-9_]{20,}", 0),
	(r"AKIA[0-9A-Z]{16}", 0),
	(r"([Bb]earer )[A-Za-z0-9._~+/=-]{8,}", 1),
	(r"([A-Za-z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)[A-Za-z0-9_]*[=:] *)[^\s\"']+", 1),
]


def redact_secrets(text: str) -> str:
	"""Replace likely credentials in *text* with [REDACTED]."""
	out = text
	for pattern, group in _REDACT_RULES:

		def replace(match: re.Match, group: int = group) -> str:
			prefix = match.group(group) if group else ""
			return prefix + "[REDACTED]"

		out = re.sub(pattern, replace, out)
	return out


def log(message: str) -> None:
	"""Write a diagnostic line to stderr; callers never pass a key value."""
	print(message, file=sys.stderr)


@dataclass
class KeyInfo:
	"""One candidate API key and its measured remaining allowance."""

	name: str
	value: str
	remaining: float = 0.0
	exhausted: bool = False
	error: str | None = None


@dataclass
class ChatResult:
	"""The useful parts of one successful chat completion response."""

	text: str
	finish_reason: str = ""
	prompt_tokens: int = 0
	completion_tokens: int = 0
	reasoning_tokens: int = 0
	cost: float | None = None


class ChatError(Exception):
	"""A failed chat call classified strictly by HTTP status or transport."""

	def __init__(self, message: str, *, retryable: bool = False, auth: bool = False) -> None:
		self.message = message
		self.retryable = retryable
		self.auth = auth
		super().__init__(message)


def _as_int(value: object) -> int:
	"""Return *value* as an int when numeric, otherwise 0."""
	return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def remaining(data: dict) -> tuple[float, bool]:
	"""Compute conservative remaining USD and whether any allowance is exhausted."""

	def number(value: object) -> float | None:
		if isinstance(value, (int, float)) and not isinstance(value, bool):
			return float(value)
		return None

	values: list[float] = []
	exhausted = False
	for budget in data.get("budgets") or []:
		if not isinstance(budget, dict):
			continue
		if budget.get("provider") == "openrouter" and budget.get("unit") == "usd":
			value = number(budget.get("remaining"))
			if value is not None:
				values.append(value)
			if budget.get("status") == "exhausted":
				exhausted = True
	session = (data.get("meters") or {}).get("session") or {}
	if not isinstance(session, dict):
		session = {}
	limit, used = number(session.get("limit")), number(session.get("used"))
	if limit is not None and used is not None:
		values.append(limit - used)
	if session.get("status") == "exhausted":
		exhausted = True
	if exhausted:
		return 0.0, True
	return (min(values) if values else 0.0), False


def candidate_keys() -> list[tuple[str, str]]:
	"""Return validly shaped keys from BAYLEAF_API_KEY* env vars, in order."""
	names = ["BAYLEAF_API_KEY", *(f"BAYLEAF_API_KEY_{i}" for i in range(1, 6))]
	for name in os.environ:
		if re.fullmatch(r"BAYLEAF_API_KEY_\d+", name) and name not in names:
			names.append(name)
	keys = []
	for name in names:
		value = os.environ.get(name, "").strip()
		if not value:
			continue
		if not value.startswith(KEY_PREFIX):
			log(f"Key {name}: not an app token; skipping")
			continue
		keys.append((name, value))
	return keys


def query_usage(name: str, key: str, *, sleep=None) -> KeyInfo:
	"""Query /usage once for one key and compute its remaining allowance."""
	info = KeyInfo(name, key)
	url = os.environ.get("BAYLEAF_USAGE_URL", "https://api.bayleaf.dev/usage")
	sleep = sleep or time.sleep
	request = urllib.request.Request(
		url,
		headers={"Authorization": f"Bearer {key}", "User-Agent": "review-bot/2.0"},
	)
	for attempt in range(3):
		try:
			with urllib.request.urlopen(request, timeout=10) as response:
				data = json.loads(response.read().decode("utf-8", "replace"))
			info.remaining, info.exhausted = remaining(data)
			return info
		except urllib.error.HTTPError as exc:
			info.error = f"HTTP {exc.code}"
			if exc.code == 401:
				return info
		except (urllib.error.URLError, TimeoutError, OSError):
			info.error = "usage query failed"
		if attempt < 2:
			sleep(2 * attempt + 1)
	return info


def rank_keys(*, sleep=None) -> tuple[list[KeyInfo], str | None]:
	"""Rank usable keys by remaining balance; report why none were usable."""
	candidates = candidate_keys()
	if not candidates:
		return [], "none"
	usable: list[KeyInfo] = []
	any_error = False
	for name, value in candidates:
		info = query_usage(name, value, sleep=sleep)
		if info.exhausted:
			log(f"Key {name}: exhausted")
		elif info.error:
			any_error = True
			log(f"Key {name}: {info.error}")
		else:
			log(f"Key {name}: remaining ${info.remaining:.4f}")
		if info.error is None and not info.exhausted and info.remaining > 0.0:
			usable.append(info)
	usable.sort(key=lambda item: item.remaining, reverse=True)
	if usable:
		return usable, None
	return [], ("unavailable" if any_error else "exhausted")


def _retry_after(exc: urllib.error.HTTPError, attempt: int) -> float:
	"""Honor a numeric Retry-After header, else use exponential backoff."""
	header = exc.headers.get("Retry-After") if exc.headers else None
	try:
		return float(header) if header is not None else float(2**attempt * 2)
	except (TypeError, ValueError):
		return float(2**attempt * 2)


def chat_completion(info: KeyInfo, alias: str, prompt: str, *, sleep=None) -> ChatResult:
	"""Call the OpenAI-compatible chat endpoint, classifying failures by status."""
	url = os.environ.get("BAYLEAF_CHAT_URL", "https://api.bayleaf.dev/v1/chat/completions")
	sleep = sleep or time.sleep
	payload = {
		"model": MODEL_IDS[alias],
		"messages": [{"role": "user", "content": prompt}],
		"reasoning": {"effort": EFFORTS[alias]},
	}
	request = urllib.request.Request(
		url,
		data=json.dumps(payload).encode("utf-8"),
		method="POST",
		headers={
			"Authorization": f"Bearer {info.value}",
			"Content-Type": "application/json",
			"User-Agent": "review-bot/2.0",
		},
	)
	for attempt in range(3):
		try:
			with urllib.request.urlopen(request, timeout=TIMEOUTS[alias]) as response:
				data = json.loads(response.read().decode("utf-8", "replace"))
			text = ""
			choices = data.get("choices") or []
			if choices and isinstance(choices[0], dict):
				message = choices[0].get("message") or {}
				text = message.get("content") or ""
			if not isinstance(text, str) or not text.strip():
				raise ChatError("empty response body", retryable=True)
			result = ChatResult(text=text)
			result.finish_reason = str(choices[0].get("finish_reason") or "")
			usage = data.get("usage") or {}
			result.prompt_tokens = _as_int(usage.get("prompt_tokens"))
			result.completion_tokens = _as_int(usage.get("completion_tokens"))
			details = usage.get("completion_tokens_details") or {}
			result.reasoning_tokens = _as_int(details.get("reasoning_tokens")) or _as_int(
				usage.get("reasoning_tokens")
			)
			for field_name in ("cost", "total_cost", "estimated_cost"):
				cost = usage.get(field_name)
				if isinstance(cost, (int, float)) and not isinstance(cost, bool):
					result.cost = float(cost)
					break
			if result.cost is None and isinstance(data.get("cost"), (int, float)):
				result.cost = float(data["cost"])
			return result
		except urllib.error.HTTPError as exc:
			detail = redact_secrets(exc.read().decode("utf-8", "replace"))[:400]
			message = f"HTTP {exc.code}: {detail}"
			if exc.code in (402, 403):
				raise ChatError(message, auth=True) from None
			if exc.code in (400, 401):
				raise ChatError(message) from None
			if exc.code == 429 or 500 <= exc.code < 600:
				if attempt < 2:
					delay = _retry_after(exc, attempt)
					log(f"{alias}: {message}; retrying in {delay:g}s")
					sleep(delay)
					continue
				raise ChatError(message, retryable=True) from None
			raise ChatError(message) from None
		except json.JSONDecodeError as exc:
			raise ChatError(f"malformed response: {exc}") from None
		except (urllib.error.URLError, TimeoutError, OSError) as exc:
			message = f"transport error: {redact_secrets(str(exc))}"
			if attempt < 2:
				sleep(float([2, 6][attempt]))
				continue
			raise ChatError(message, retryable=True) from None
		except ChatError as exc:
			# Retry a retryable error raised from the try body (empty response
			# body) on the same key. Errors raised inside sibling except blocks
			# already did their own retries, so they are not caught here.
			if exc.retryable and attempt < 2:
				sleep(float([2, 6][attempt]))
				continue
			raise
	raise ChatError("chat call exhausted retries")


def cap_utf8(text: str, limit: int, note: str) -> str:
	"""Cut *text* to *limit* UTF-8 bytes and append a truncation note."""
	raw = text.encode("utf-8", "replace")
	if len(raw) <= limit:
		return text
	return raw[:limit].decode("utf-8", "ignore") + note


def _diff_preview(diff: str, limit: int) -> str:
	"""Build a bounded diff preview that samples every changed file when over *limit*."""
	if len(diff.encode("utf-8", "replace")) <= limit:
		return diff
	sections = re.split(r"(?m)(?=^diff --git )", diff)
	sections = [section for section in sections if section.strip()]
	if len(sections) <= 1:
		return cap_utf8(diff, limit, f"\n[... diff preview truncated at {limit} bytes ...]\n")
	per_file = max(300, limit // len(sections))
	excerpts = [
		cap_utf8(section, per_file, "\n[... file excerpt truncated ...]\n") for section in sections
	]
	combined = "\n".join(excerpts)
	return cap_utf8(combined, limit, f"\n[... diff preview truncated at {limit} bytes ...]\n")


def _read(path: str) -> str:
	"""Read a text file, returning an empty string when it is absent."""
	try:
		with open(path, encoding="utf-8", errors="replace") as handle:
			return handle.read()
	except OSError:
		return ""


def _write(path: str, text: str) -> None:
	"""Write text to a file, creating its parent directory if needed."""
	os.makedirs(os.path.dirname(path), exist_ok=True)
	with open(path, "w", encoding="utf-8") as handle:
		handle.write(text)


def build_flash_prompt(pr_body: str, diff_stat: str, diff: str, candidates_path: str) -> str:
	"""Assemble the file-ranking prompt with metadata and capped context."""
	limit = int(os.environ.get("FLASH_DIFF_PREVIEW_BYTES", "25000"))
	preview = _diff_preview(diff, limit)
	parts = [
		"You are ranking repository files for a code review.\n\n",
		"## PR description\n\n" + pr_body + "\n\n",
		"## Diff stat\n\n```\n" + diff_stat + "\n```\n\n",
		"## Diff preview\n\n```diff\n" + preview + "\n```\n\n",
	]
	workspace = os.environ.get("GITHUB_WORKSPACE", "")
	tach_path = os.path.join(workspace, "tach.toml") if workspace else ""
	tach = _read(tach_path)
	if tach:
		module_map = cap_utf8(tach, 8000, "\n[... tach.toml truncated ...]\n")
		parts.append("## Module map (tach.toml)\n\n```\n" + module_map + "\n```\n\n")
	parts.append("## Candidate files\n\n")
	try:
		with open(candidates_path, encoding="utf-8") as handle:
			data = json.load(handle)
		candidates = data.get("candidates", [])
	except (OSError, ValueError):
		candidates = []
	for item in candidates:
		line = f"- {item.get('path', '?')} ({item.get('size', 0)} bytes, "
		line += f"tier {item.get('tier') or 'unranked'})"
		if item.get("summary"):
			line += " - " + str(item["summary"])
		parts.append(line + "\n")
	parts.append(
		"\nReturn ONLY a JSON array of file paths, ordered from most to least "
		"important for reviewing this PR. Select strictly from the candidate list.\n"
	)
	return "".join(parts)


def build_review_prompt(
	rules: str,
	pr_body: str,
	ci_status: str,
	ci_output: str,
	diff_stat: str,
	diff: str,
	repo_context: str,
	commits: str = "",
) -> str:
	"""Assemble the single review prompt with explicit section boundaries."""
	banner = CI_BANNERS.get(ci_status, CI_BANNERS["unavailable"])
	parts = [PREAMBLE, "\n---\n\n## Base-branch review rules\n\n", rules]
	parts.append("\n---\n\n## Pull request description\n\n" + pr_body)
	parts.append("\n---\n\n## CI status & output\n\n" + banner + "\n")
	if ci_output.strip():
		parts.append("\n" + ci_output)
	if commits.strip():
		parts.append("\n---\n\n## Pull request commits\n\n```\n" + commits.strip() + "\n```\n")
	parts.append("\n---\n\n## Pull request diff stat\n\n```\n" + diff_stat + "\n```\n")
	parts.append("\n---\n\n## Pull request diff (lines changed by this PR)\n\n```diff\n")
	parts.append(diff + "\n```\n")
	parts.append("\n---\n\n## Repository context\n\n" + repo_context)
	return "".join(parts)


def rank_files(
	keys: list[KeyInfo], prompt: str, candidates_path: str
) -> tuple[list[str], ChatResult | None]:
	"""Rank candidate files with flash, falling back to deterministic tiers."""
	result = None
	for info in keys:
		try:
			result = chat_completion(info, "flash", prompt)
			break
		except ChatError as exc:
			log(f"flash ranker on {info.name} failed: {exc.message}")
			if exc.auth:
				continue
	if result is not None:
		ranked = prc.parse_ranked_paths(result.text)
		if ranked:
			return ranked, result
	log("flash ranker produced no paths; using Tier 0 + Tier 1 fallback")
	try:
		with open(candidates_path, encoding="utf-8") as handle:
			data = json.load(handle)
		return list(data.get("tier0", [])) + list(data.get("tier1", [])), result
	except (OSError, ValueError):
		return [], result


def footer(result: ChatResult, alias: str, info: KeyInfo, flash: ChatResult | None) -> str:
	"""Build the single spend and reasoning-token telemetry footer."""
	line = f"\n\n---\n<sub>review-bot · {alias} ({EFFORTS[alias]})"
	cost = ((flash.cost if flash else None) or 0.0) + (result.cost or 0.0)
	if cost:
		line += f" · ${cost:.4f} API spend"
	tokens = result.reasoning_tokens or (flash.reasoning_tokens if flash else 0)
	if tokens:
		line += f" · {tokens:,} reasoning tokens"
	return line + f" · key {info.name}</sub>\n"


def failure_comment(attempts: list[str]) -> str:
	"""Build an actionable comment listing the exact failure per key."""
	lines = ["> **Review bot could not complete the review.**"]
	lines.extend(f"> - {attempt}" for attempt in attempts)
	if not attempts:
		lines.append("> - No usable review key was available.")
	return "\n".join(lines) + "\n"


def _env_int(name: str, default: int) -> int:
	"""Read a positive integer from the environment."""
	try:
		return max(0, int(os.environ.get(name, str(default))))
	except ValueError:
		return default


def _diff_stat(workspace: str, base_ref: str) -> str:
	"""Return the PR diff stat, fail-open when git cannot produce it."""
	try:
		run = subprocess.run(
			["git", "-C", workspace, "diff", "--stat", f"origin/{base_ref}...HEAD"],
			capture_output=True,
			text=True,
			check=False,
		)
		return run.stdout.strip() or "(diff stat unavailable)"
	except OSError:
		return "(diff stat unavailable)"


def _commits(workspace: str, base_ref: str) -> str:
	"""Return the PR commit subjects, fail-open when git cannot produce it."""
	try:
		run = subprocess.run(
			["git", "-C", workspace, "log", "--oneline", f"origin/{base_ref}..HEAD"],
			capture_output=True,
			text=True,
			check=False,
		)
		return run.stdout.strip()
	except OSError:
		return ""


def _attempt_review(
	info: KeyInfo, alias: str, prompt: str
) -> tuple[ChatResult | None, str | None, bool]:
	"""Try one model on one key; return (result, error message, auth failure)."""
	try:
		return chat_completion(info, alias, prompt), None, False
	except ChatError as exc:
		return None, exc.message, exc.auth


def run() -> None:
	"""Run the full single-turn review and write review.md."""
	temp = os.environ.get("RUNNER_TEMP", "/tmp")
	review_dir = os.environ.get("REVIEW_DIR", os.path.join(temp, "review"))
	os.makedirs(review_dir, exist_ok=True)
	review_md = os.path.join(review_dir, "review.md")
	workspace = os.environ.get("GITHUB_WORKSPACE", ".")
	candidates_path = os.path.join(temp, "candidates.json")

	keys, reason = rank_keys()
	if not keys:
		if reason == "none":
			note = (
				"> **BayLeaf review skipped:** no valid BAYLEAF_API_KEY* secrets are configured. "
				"Add an app token (sk-bayleaf-grant-...) named BAYLEAF_API_KEY or "
				"BAYLEAF_API_KEY_1..5."
			)
		elif reason == "exhausted":
			note = "> **BayLeaf review skipped:** all configured keys are exhausted (remaining $0)."
		else:
			note = "> **BayLeaf review skipped:** every configured key failed its usage query."
		_write(review_md, note + "\n")
		log(note)
		return

	# Deterministic candidates, generated by the trusted packer module.
	try:
		prc.cmd_prepare(
			argparse.Namespace(
				git_dir=workspace,
				base_ref=os.environ.get("BASE_REF", "main"),
				output=candidates_path,
			)
		)
	except Exception as exc:
		log(f"prepare failed: {redact_secrets(str(exc))}; using empty candidates")
		_write(candidates_path, '{"tier0":[],"tier1":[],"candidates":[]}\n')

	pr_body = _read(os.path.join(review_dir, "pr-body.md"))
	diff = _read(os.path.join(temp, "pr.diff"))
	capped_diff = cap_utf8(
		diff,
		_env_int("DIFF_CAP_BYTES", 150000),
		"\n[Diff truncated by the review bot; files after the cut were not reviewed.]\n",
	)
	base_ref = os.environ.get("BASE_REF", "main")
	diff_stat = _diff_stat(workspace, base_ref)
	commits = _commits(workspace, base_ref)
	flash_prompt = build_flash_prompt(pr_body, diff_stat, diff, candidates_path)
	ranked, flash_result = rank_files(keys, flash_prompt, candidates_path)
	ranked_path = os.path.join(temp, "ranked.txt")
	_write(ranked_path, "\n".join(ranked) + ("\n" if ranked else ""))

	repo_context = os.path.join(temp, "repo-context.md")
	try:
		prc.cmd_pack(
			argparse.Namespace(
				git_dir=workspace,
				candidates=candidates_path,
				ranked=ranked_path,
				output=repo_context,
				repo_cap=_env_int("REPO_CONTEXT_CAP_BYTES", 350000),
				file_cap=_env_int("FILE_CAP_BYTES", 40000),
			)
		)
	except Exception as exc:
		log(f"pack failed: {redact_secrets(str(exc))}; reviewing with the diff only")
		_write(repo_context, "# Repository context\n\nPacking failed; PR diff only.\n")

	prompt = build_review_prompt(
		_read(os.path.join(review_dir, "reviewbot.md")),
		pr_body,
		_read(os.path.join(review_dir, "ci-status.txt")).strip(),
		_read(os.path.join(review_dir, "ci-output.txt")),
		diff_stat,
		capped_diff,
		_read(repo_context),
		commits=commits,
	)

	minimum = 0.25
	with contextlib.suppress(ValueError):
		minimum = float(os.environ.get("REVIEW_PRO_MIN_USD", "0.25"))
	attempts: list[str] = []
	for info in keys:
		aliases = ["pro", "flash"] if info.remaining >= minimum else ["flash"]
		for alias in aliases:
			result, message, auth = _attempt_review(info, alias, prompt)
			if result is not None:
				_write(review_md, result.text.rstrip() + footer(result, alias, info, flash_result))
				log(f"review completed with {alias} on {info.name}")
				return
			attempts.append(f"{info.name} ({alias}): {message}")
			log(f"{alias} on {info.name} failed: {message}")
			if auth:
				break
	_write(review_md, failure_comment(attempts))


def main() -> None:
	"""Entry point for the redact helper and the review run."""
	parser = argparse.ArgumentParser(description=__doc__)
	sub = parser.add_subparsers(dest="command", required=True)
	sub.add_parser("run", help="run the review and write review.md")
	sub.add_parser("redact", help="redact likely credentials from stdin")
	args = parser.parse_args()
	if args.command == "redact":
		sys.stdout.write(redact_secrets(sys.stdin.read()))
	else:
		run()


if __name__ == "__main__":
	main()
