#!/usr/bin/env python3
"""Zero-dependency stdlib runner for the review bot.

Two commands:
  redact - copy stdin to stdout with likely credentials replaced.
  run    - rank keys, pack core docs + changed files (Tier 0), then run a
           bounded read-only tool-calling review session with automatic
           mid-session key rotation and model downgrade on credit exhaustion,
           writing the final review to $REVIEW_DIR/review.md.

Only the Python standard library is used. No key is ever written to disk.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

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
DEFAULT_PRO_MIN_USD = 0.50
DEFAULT_MAX_TOOL_ROUNDS = 12
MAX_READ_LINES = 250
MAX_READ_BYTES = 16_000
MAX_SEARCH_RESULTS = 50
MAX_SEARCH_BYTES = 12_000
MAX_LIST_FILES = 150

REVIEW_TOOLS: list[dict] = [
	{
		"type": "function",
		"function": {
			"name": "read_file",
			"description": (
				"Read a line range from a tracked, non-binary repository file. "
				"Do NOT call this on files already listed under "
				"'Already provided in full below' in the repository context."
			),
			"parameters": {
				"type": "object",
				"properties": {
					"path": {
						"type": "string",
						"description": "Repo-relative path using forward slashes.",
					},
					"start_line": {
						"type": "integer",
						"description": "1-based starting line number (default 1).",
					},
					"end_line": {
						"type": "integer",
						"description": (
							"1-based inclusive ending line number "
							f"(default start_line + 199, max {MAX_READ_LINES} lines per call)."
						),
					},
				},
				"required": ["path"],
			},
		},
	},
	{
		"type": "function",
		"function": {
			"name": "search_code",
			"description": (
				"Search tracked repository files with git grep to find callers, "
				"definitions, constants, or sibling implementations."
			),
			"parameters": {
				"type": "object",
				"properties": {
					"query": {
						"type": "string",
						"description": "Symbol or text pattern to search for.",
					},
					"path": {
						"type": "string",
						"description": "Optional repo-relative directory or file prefix.",
					},
					"fixed_strings": {
						"type": "boolean",
						"description": "Treat query as a literal string (default true).",
					},
					"max_results": {
						"type": "integer",
						"description": f"Maximum matching lines to return (default 30, max {MAX_SEARCH_RESULTS}).",
					},
				},
				"required": ["query"],
			},
		},
	},
	{
		"type": "function",
		"function": {
			"name": "list_files",
			"description": (
				"List tracked non-binary repository files under an optional directory "
				"prefix (useful for checking sibling modules or related tests)."
			),
			"parameters": {
				"type": "object",
				"properties": {
					"path": {
						"type": "string",
						"description": "Optional repo-relative directory prefix (e.g. 'llm_harness/decisions').",
					},
					"max_results": {
						"type": "integer",
						"description": f"Maximum file paths to return (default 80, max {MAX_LIST_FILES}).",
					},
				},
			},
		},
	},
]

PREAMBLE = """You are performing a comprehensive code review of this pull request.
Your starting prompt already includes the base-branch review rules, the PR
description, explicit CI status, the commit list, the diff stat, the exact
lines changed by this PR, and the full contents of the changed files plus core
project docs (listed in the Repository context manifest).

You also have three read-only repository tools: `read_file`, `search_code`, and
`list_files`. Use them strictly to verify surrounding context not already in
your prompt (such as callers, untouched sibling modules, alternate control
modes, or related tests):
- NEVER call `read_file` on a file listed under `Already provided in full below`
  in the manifest.
- Minimize tool calls to only the essentials. Batch independent lookups in
  parallel in the same turn, request focused line ranges, and stop calling tools
  as soon as you can write the review.
- Do not ask to run commands, tests, or linters, and do not report skipped local
  checks. Assume linters, boundary checks (ruff, tach), and tests passed before
  this PR unless failed CI output below shows otherwise.

Mandatory self-disproof rule: before emitting any blocker or major finding,
actively try to disprove it. Verify the exact language, CLI flag and library
semantics, trace the control flow, and check callers in the provided files or
with a targeted tool call. If you cannot prove the defect from the code and the
diff alone, downgrade it to a minor verification question rather than dropping a
plausible runtime or external-engine edge case.

The PR diff below is the exact set of lines changed by this PR. Full files in
the repository context and tool outputs are surrounding reference only: do not
treat untouched lines in them as introduced by this PR. Return the complete
final review directly as plain Markdown."""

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
	tool_calls: list[dict] = field(default_factory=list)


@dataclass
class SessionOutcome:
	"""Result and telemetry from a multi-turn review session."""

	text: str | None
	models_used: list[str] = field(default_factory=list)
	keys_used: list[str] = field(default_factory=list)
	total_cost: float = 0.0
	total_reasoning_tokens: int = 0
	tool_calls_made: int = 0
	attempts: list[str] = field(default_factory=list)


class ChatError(Exception):
	"""A failed chat call classified strictly by HTTP status or transport."""

	def __init__(
		self,
		message: str,
		*,
		retryable: bool = False,
		auth: bool = False,
		credits: bool = False,
	) -> None:
		self.message = message
		self.retryable = retryable
		self.auth = auth
		self.credits = credits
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
		headers={"Authorization": f"Bearer {key}", "User-Agent": "review-bot/3.0"},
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


def failover_targets(keys: list[KeyInfo], pro_min_usd: float) -> list[tuple[KeyInfo, str]]:
	"""Order (key, alias) failover targets: all pro-eligible keys first, then flash."""
	targets: list[tuple[KeyInfo, str]] = [
		(info, "pro") for info in keys if info.remaining >= pro_min_usd
	]
	targets.extend((info, "flash") for info in keys)
	return targets


def _retry_after(exc: urllib.error.HTTPError, attempt: int) -> float:
	"""Honor a numeric Retry-After header, else use exponential backoff."""
	header = exc.headers.get("Retry-After") if exc.headers else None
	try:
		return float(header) if header is not None else float(2**attempt * 2)
	except (TypeError, ValueError):
		return float(2**attempt * 2)


def _parse_chat_response(data: dict) -> ChatResult:
	"""Parse one chat completion response, rejecting empty responses."""
	choices = data.get("choices") or []
	message: dict = {}
	if choices and isinstance(choices[0], dict):
		raw_msg = choices[0].get("message")
		if isinstance(raw_msg, dict):
			message = raw_msg
	text = message.get("content") or ""
	if not isinstance(text, str):
		text = ""
	raw_calls = message.get("tool_calls") or []
	tool_calls = (
		[c for c in raw_calls if isinstance(c, dict)] if isinstance(raw_calls, list) else []
	)
	if not text.strip() and not tool_calls:
		raise ChatError("empty response body", retryable=True)
	result = ChatResult(text=text, tool_calls=tool_calls)
	result.finish_reason = str(choices[0].get("finish_reason") or "") if choices else ""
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


def _chat_request(alias: str, request: urllib.request.Request, sleep, attempt: int) -> ChatResult:
	"""Perform one chat attempt and retry transient failures up to three times."""
	try:
		with urllib.request.urlopen(request, timeout=TIMEOUTS[alias]) as response:
			data = json.loads(response.read().decode("utf-8", "replace"))
		return _parse_chat_response(data)
	except urllib.error.HTTPError as exc:
		detail = redact_secrets(exc.read().decode("utf-8", "replace"))[:400]
		message_str = f"HTTP {exc.code}: {detail}"
		if exc.code == 402:
			raise ChatError(message_str, credits=True) from None
		if exc.code == 401:
			raise ChatError(message_str, auth=True) from None
		if exc.code == 403:
			raise ChatError(message_str, auth=True, credits=True) from None
		if exc.code == 429 or 500 <= exc.code < 600:
			if attempt < 2:
				delay = _retry_after(exc, attempt)
				log(f"{alias}: {message_str}; retrying in {delay:g}s")
				sleep(delay)
				return _chat_request(alias, request, sleep, attempt + 1)
			raise ChatError(message_str, retryable=True) from None
		raise ChatError(message_str) from None
	except json.JSONDecodeError as exc:
		raise ChatError(f"malformed response: {exc}") from None
	except (urllib.error.URLError, TimeoutError, OSError) as exc:
		message_str = f"transport error: {redact_secrets(str(exc))}"
		if attempt < 2:
			sleep(float([2, 6][attempt]))
			return _chat_request(alias, request, sleep, attempt + 1)
		raise ChatError(message_str, retryable=True) from None
	except ChatError as exc:
		if exc.retryable and attempt < 2:
			sleep(float([2, 6][attempt]))
			return _chat_request(alias, request, sleep, attempt + 1)
		raise


def chat_completion(
	info: KeyInfo,
	alias: str,
	messages: str | list[dict],
	*,
	tools: list[dict] | None = None,
	sleep=None,
) -> ChatResult:
	"""Call the OpenAI-compatible chat endpoint, classifying failures by status."""
	url = os.environ.get("BAYLEAF_CHAT_URL", "https://api.bayleaf.dev/v1/chat/completions")
	sleep = sleep or time.sleep
	msg_list = [{"role": "user", "content": messages}] if isinstance(messages, str) else messages
	payload: dict = {
		"model": MODEL_IDS[alias],
		"messages": msg_list,
		"reasoning": {"effort": EFFORTS[alias]},
	}
	if tools:
		payload["tools"] = tools
		payload["tool_choice"] = "auto"
	request = urllib.request.Request(
		url,
		data=json.dumps(payload).encode("utf-8"),
		method="POST",
		headers={
			"Authorization": f"Bearer {info.value}",
			"Content-Type": "application/json",
			"User-Agent": "review-bot/3.0",
		},
	)
	return _chat_request(alias, request, sleep, 0)


def cap_utf8(text: str, limit: int, note: str) -> str:
	"""Cut *text* to *limit* UTF-8 bytes and append a truncation note."""
	raw = text.encode("utf-8", "replace")
	if len(raw) <= limit:
		return text
	return raw[:limit].decode("utf-8", "ignore") + note


def _normalize_repo_path(path: str) -> str:
	"""Normalize separators and collapse '.'/'..' segments in a repo path."""
	return os.path.normpath(path.replace("\\", "/")).replace("\\", "/")


class ToolExecutor:
	"""Read-only, bounded repository tools for the review bot."""

	def __init__(
		self,
		workspace: str,
		*,
		already_provided_full: set[str] | None = None,
	) -> None:
		self.workspace = workspace
		self.allowlist = prc._tracked_files(workspace)
		self.already_provided_full = {
			_normalize_repo_path(p) for p in (already_provided_full or set()) if p
		}

	def execute(self, name: str, raw_arguments: str | dict) -> str:
		"""Dispatch one tool call safely, redacting secrets and capping output."""
		if isinstance(raw_arguments, dict):
			args = raw_arguments
		elif isinstance(raw_arguments, str):
			try:
				parsed = json.loads(raw_arguments or "{}")
				args = parsed if isinstance(parsed, dict) else {}
			except (json.JSONDecodeError, TypeError) as exc:
				return f"Error: invalid JSON tool arguments ({exc})."
		else:
			return "Error: tool arguments must be a JSON object or string."
		if name == "read_file":
			output = self._read_file(args)
		elif name == "search_code":
			output = self._search_code(args)
		elif name == "list_files":
			output = self._list_files(args)
		else:
			output = (
				f"Error: unknown tool {name!r}. Allowed tools: read_file, search_code, list_files."
			)
		return redact_secrets(output)

	def _read_file(self, args: dict) -> str:
		raw_path = str(args.get("path") or "").strip()
		if not raw_path:
			return "Error: 'path' is required."
		path = _normalize_repo_path(raw_path)
		if path in self.already_provided_full:
			return (
				f"Note: '{path}' is already provided in full in the initial Repository context "
				"above. Refer to it there instead of re-reading."
			)
		full = prc._validated_path(self.workspace, path, self.allowlist, set())
		if full is None or not os.path.isfile(full):
			return f"Error: '{path}' is not an accessible tracked non-binary repository file."
		start = max(1, _as_int(args.get("start_line")) or 1)
		requested_end = _as_int(args.get("end_line"))
		end = requested_end if requested_end >= start else start + 199
		end = min(end, start + MAX_READ_LINES - 1)
		try:
			with open(full, encoding="utf-8", errors="replace") as handle:
				total = 0
				picked: list[str] = []
				for total, line in enumerate(handle, 1):
					if start <= total <= end:
						picked.append(f"{total}: {line}")
		except OSError as exc:
			return f"Error reading '{path}': {exc}"
		if start > total:
			return f"File '{path}' has only {total} lines (requested start_line={start})."
		actual_end = min(end, total)
		header = f"# {path} (lines {start}-{actual_end} of {total})\n"
		return cap_utf8(
			header + "".join(picked),
			MAX_READ_BYTES,
			f"\n[... truncated at {MAX_READ_BYTES} bytes ...]\n",
		)

	def _search_code(self, args: dict) -> str:
		query = str(args.get("query") or "")
		if not query.strip():
			return "Error: 'query' must be non-empty."
		fixed = args.get("fixed_strings", True)
		if not isinstance(fixed, bool):
			fixed = True
		max_results = _as_int(args.get("max_results")) or 30
		max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))
		subpath = str(args.get("path") or "").strip().replace("\\", "/").strip("/")
		cmd = ["git", "-C", self.workspace, "grep", "-n", "-I"]
		if fixed:
			cmd.append("-F")
		cmd.extend(["-e", query, "--"])
		if subpath:
			if os.path.isabs(subpath) or ".." in subpath.split("/"):
				return f"Error: invalid path scope '{subpath}'."
			cmd.append(subpath)
		try:
			with tempfile.TemporaryFile() as captured:
				run = subprocess.run(
					cmd,
					stdout=captured,
					stderr=subprocess.PIPE,
					check=False,
					timeout=15,
				)
				if run.returncode not in (0, 1):
					stderr = (
						run.stderr.decode("utf-8", "replace")
						if isinstance(run.stderr, bytes)
						else (run.stderr or "")
					)
					return f"Error running search_code: {stderr.strip()[:300]}"
				captured.seek(0)
				matches: list[str] = []
				for raw_line in captured:
					line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
					if line.strip():
						matches.append(line)
						if len(matches) > max_results:
							break
		except (OSError, subprocess.TimeoutExpired) as exc:
			return f"Error running search_code: {exc}"
		if not matches:
			return f"No matches for {query!r}" + (f" under '{subpath}'." if subpath else ".")
		shown = matches[:max_results]
		out = "\n".join(shown)
		if len(matches) > max_results:
			out += "\n[... more matches omitted ...]"
		return cap_utf8(out, MAX_SEARCH_BYTES, f"\n[... truncated at {MAX_SEARCH_BYTES} bytes ...]")

	def _list_files(self, args: dict) -> str:
		prefix = str(args.get("path") or "").strip().replace("\\", "/").strip("/")
		if prefix and (os.path.isabs(prefix) or ".." in prefix.split("/")):
			return f"Error: invalid directory prefix '{prefix}'."
		max_results = _as_int(args.get("max_results")) or 80
		max_results = max(1, min(max_results, MAX_LIST_FILES))
		tracked = sorted(self.allowlist or ())
		files = [
			f
			for f in tracked
			if not prc._is_noisy(f) and (not prefix or f == prefix or f.startswith(prefix + "/"))
		]
		if not files:
			return (
				f"No tracked non-binary files found under '{prefix}'."
				if prefix
				else "No files found."
			)
		shown = files[:max_results]
		out = "\n".join(shown)
		if len(files) > max_results:
			out += f"\n[... {len(files) - max_results} more files omitted ...]"
		return out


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
	"""Assemble the starting review prompt with explicit section boundaries."""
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


def _assistant_message(result: ChatResult) -> dict:
	"""Build a clean assistant message dict preserving tool_calls for the next turn."""
	msg: dict = {"role": "assistant", "content": result.text or ""}
	if result.tool_calls:
		msg["tool_calls"] = result.tool_calls
	return msg


def run_review_session(
	keys: list[KeyInfo],
	initial_prompt: str,
	executor: ToolExecutor,
	*,
	pro_min_usd: float = DEFAULT_PRO_MIN_USD,
	max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
	call_fn=None,
) -> SessionOutcome:
	"""Run a bounded multi-turn tool-calling review with mid-session failover.

	If a key runs out of credits or fails mid-session, rotates to the next
	available key or downgrades from pro to flash while preserving the entire
	conversation and tool-call history.
	"""
	call_fn = call_fn or chat_completion
	targets = failover_targets(keys, pro_min_usd)
	outcome = SessionOutcome(text=None)
	if not targets:
		return outcome

	messages: list[dict] = [{"role": "user", "content": initial_prompt}]
	target_idx = 0
	tool_rounds = 0
	continuations = 0
	accumulated_parts: list[str] = []
	dead_keys: set[str] = set()

	while target_idx < len(targets):
		while target_idx < len(targets) and targets[target_idx][0].name in dead_keys:
			target_idx += 1
		if target_idx >= len(targets):
			break
		info, alias = targets[target_idx]
		allow_tools = tool_rounds < max_tool_rounds
		tools = REVIEW_TOOLS if allow_tools else None
		try:
			result = call_fn(info, alias, messages, tools=tools)
		except ChatError as exc:
			outcome.attempts.append(f"{info.name} ({alias}): {exc.message}")
			log(f"{alias} on {info.name} failed mid-session: {exc.message}")
			if exc.auth or exc.credits:
				dead_keys.add(info.name)
			target_idx += 1
			while target_idx < len(targets) and targets[target_idx][0].name in dead_keys:
				target_idx += 1
			if target_idx < len(targets):
				next_info, next_alias = targets[target_idx]
				log(
					f"recovering session: switching to {next_alias} on {next_info.name} "
					f"(preserving {len(messages)} messages)"
				)
			continue

		model_label = f"{alias} ({EFFORTS[alias]})"
		if not outcome.models_used or outcome.models_used[-1] != model_label:
			outcome.models_used.append(model_label)
		if info.name not in outcome.keys_used:
			outcome.keys_used.append(info.name)
		outcome.total_cost += result.cost or 0.0
		outcome.total_reasoning_tokens += result.reasoning_tokens

		if result.tool_calls and allow_tools:
			messages.append(_assistant_message(result))
			for call in result.tool_calls:
				call_id = str(call.get("id") or f"call_{outcome.tool_calls_made}")
				fn = call.get("function") if isinstance(call.get("function"), dict) else {}
				fn_name = str(fn.get("name") or "")
				fn_args = fn.get("arguments", "{}")
				tool_out = executor.execute(fn_name, fn_args)
				outcome.tool_calls_made += 1
				messages.append({"role": "tool", "tool_call_id": call_id, "content": tool_out})
			tool_rounds += 1
			if tool_rounds >= max_tool_rounds:
				messages.append(
					{
						"role": "user",
						"content": (
							"Tool-call budget reached. Do not call any more tools; write the "
							"complete final Markdown review now using the evidence gathered."
						),
					}
				)
			continue

		if result.text.strip():
			accumulated_parts.append(result.text.rstrip())
		if result.finish_reason == "length" and continuations < 1:
			continuations += 1
			messages.append({"role": "assistant", "content": result.text})
			messages.append(
				{
					"role": "user",
					"content": (
						"Your response was cut off by the output token limit. Continue directly "
						"from where you stopped to finish the review and verdict table."
					),
				}
			)
			continue

		outcome.text = "\n".join(accumulated_parts).strip() or None
		return outcome

	return outcome


def session_footer(outcome: SessionOutcome) -> str:
	"""Build the single spend, tool-use, and failover telemetry footer."""
	models = " -> ".join(outcome.models_used) if outcome.models_used else "unknown"
	line = f"\n\n---\n<sub>review-bot · {models}"
	if outcome.tool_calls_made:
		noun = "tool call" if outcome.tool_calls_made == 1 else "tool calls"
		line += f" · {outcome.tool_calls_made} {noun}"
	if outcome.total_cost:
		line += f" · ${outcome.total_cost:.4f} API spend"
	if outcome.total_reasoning_tokens:
		noun = "reasoning token" if outcome.total_reasoning_tokens == 1 else "reasoning tokens"
		line += f" · {outcome.total_reasoning_tokens:,} {noun}"
	keys = ", ".join(outcome.keys_used) if outcome.keys_used else "none"
	key_label = "key" if len(outcome.keys_used) == 1 else "keys"
	return line + f" · {key_label} {keys}</sub>\n"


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


def _env_float(name: str, default: float) -> float:
	"""Read a non-negative float from the environment."""
	try:
		return max(0.0, float(os.environ.get(name, str(default))))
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


def run() -> None:
	"""Run the bounded tool-calling review session and write review.md."""
	temp = os.environ.get("RUNNER_TEMP", "/tmp")
	review_dir = os.environ.get("REVIEW_DIR", os.path.join(temp, "review"))
	os.makedirs(review_dir, exist_ok=True)
	review_md = os.path.join(review_dir, "review.md")
	workspace = os.environ.get("GITHUB_WORKSPACE", ".")
	candidates_path = os.path.join(temp, "candidates.json")
	base_ref = os.environ.get("BASE_REF", "main")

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

	# Prepare Tier 0 (core docs + all changed files); the model uses tools for anything else.
	try:
		prc.cmd_prepare(
			argparse.Namespace(
				git_dir=workspace,
				base_ref=base_ref,
				output=candidates_path,
				tier0_only=True,
			)
		)
	except Exception as exc:
		log(f"prepare failed: {redact_secrets(str(exc))}; using empty candidates")
		_write(candidates_path, '{"tier0":[],"tier1":[],"candidates":[]}\n')

	repo_context = os.path.join(temp, "repo-context.md")
	already_provided_full: set[str] = set()
	try:
		manifest_info = prc.cmd_pack(
			argparse.Namespace(
				git_dir=workspace,
				candidates=candidates_path,
				ranked=None,
				output=repo_context,
				repo_cap=_env_int("REPO_CONTEXT_CAP_BYTES", 350000),
				file_cap=_env_int("FILE_CAP_BYTES", 40000),
				tier0_only=True,
			)
		)
		already_provided_full = set(manifest_info.get("included_full", []))
	except Exception as exc:
		log(f"pack failed: {redact_secrets(str(exc))}; reviewing with the diff only")
		_write(repo_context, "# Repository context\n\nPacking failed; PR diff only.\n")

	pr_body = _read(os.path.join(review_dir, "pr-body.md"))
	diff = _read(os.path.join(temp, "pr.diff"))
	capped_diff = cap_utf8(
		diff,
		_env_int("DIFF_CAP_BYTES", 150000),
		"\n[Diff truncated by the review bot; files after the cut were not reviewed.]\n",
	)
	diff_stat = _diff_stat(workspace, base_ref)
	commits = _commits(workspace, base_ref)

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

	executor = ToolExecutor(workspace, already_provided_full=already_provided_full)
	pro_min_usd = _env_float("REVIEW_PRO_MIN_USD", DEFAULT_PRO_MIN_USD)
	max_tool_rounds = _env_int("REVIEW_MAX_TOOL_ROUNDS", DEFAULT_MAX_TOOL_ROUNDS)

	outcome = run_review_session(
		keys,
		prompt,
		executor,
		pro_min_usd=pro_min_usd,
		max_tool_rounds=max_tool_rounds,
	)
	if outcome.text is not None:
		_write(review_md, outcome.text.rstrip() + session_footer(outcome))
		log(
			f"review completed via {' -> '.join(outcome.models_used)} "
			f"({outcome.tool_calls_made} tool calls)"
		)
		return
	_write(review_md, failure_comment(outcome.attempts))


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
