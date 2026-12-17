"""Tests for the stdlib review bot runner. Every HTTP call is mocked."""

import io
import json
import urllib.error

import pytest

from scripts import review_bot as rb


def _http_error(code: int, body: bytes = b'{"error":"mock"}'):
	"""Build an HTTPError with a readable body."""
	return urllib.error.HTTPError("http://mock", code, "mock", {}, io.BytesIO(body))


def _response(payload: dict):
	"""Build a fake successful response body."""
	return io.BytesIO(json.dumps(payload).encode())


@pytest.fixture
def bot_env(tmp_path, monkeypatch):
	"""Set up the env and files the runner reads, with the packer stubbed out."""
	review = tmp_path / "review"
	temp = tmp_path / "runner"
	workspace = tmp_path / "workspace"
	for directory in (review, temp, workspace):
		directory.mkdir()
	(review / "reviewbot.md").write_text("# rules\n")
	(review / "pr-body.md").write_text("PR body\n")
	(review / "ci-status.txt").write_text("failed\n")
	(review / "ci-output.txt").write_text("pytest failed\n")
	(temp / "pr.diff").write_text("diff --git a/x.py b/x.py\n+print(1)\n")
	(temp / "candidates.json").write_text(
		json.dumps(
			{
				"tier0": ["a.py"],
				"tier1": ["b.py"],
				"candidates": [{"path": "a.py", "size": 10, "tier": 0, "summary": "doc"}],
			}
		)
	)
	(workspace / "tach.toml").write_text('source_roots = ["."]\n')
	(workspace / "a.py").write_text("# a\n")
	(workspace / "b.py").write_text("# b\n")
	monkeypatch.setenv("REVIEW_DIR", str(review))
	monkeypatch.setenv("RUNNER_TEMP", str(temp))
	monkeypatch.setenv("GITHUB_WORKSPACE", str(workspace))
	monkeypatch.setenv("BASE_REF", "main")
	monkeypatch.setenv("BAYLEAF_API_KEY", "sk-bayleaf-grant-a")
	monkeypatch.setenv("BAYLEAF_API_KEY_1", "sk-bayleaf-grant-b")
	monkeypatch.setattr(rb.prc, "cmd_prepare", lambda *a, **k: None)

	def fake_pack(args):
		rb._write(args.output, "# context\n")
		return {"included_full": ["a.py"], "included_truncated": [], "omitted": []}

	monkeypatch.setattr(rb.prc, "cmd_pack", fake_pack)
	return review, temp


def _two_keys(monkeypatch):
	"""Make usage queries return two funded keys."""
	keys = {
		"BAYLEAF_API_KEY": rb.KeyInfo("BAYLEAF_API_KEY", "a", 5.0),
		"BAYLEAF_API_KEY_1": rb.KeyInfo("BAYLEAF_API_KEY_1", "b", 4.0),
	}
	monkeypatch.setattr(rb, "query_usage", lambda name, key, **k: keys[name])


def test_200_with_403_in_prose_still_succeeds(bot_env, monkeypatch):
	review, _ = bot_env
	_two_keys(monkeypatch)
	calls = []

	def fake_chat(info, alias, messages, **kwargs):
		calls.append((info.name, alias, messages))
		return rb.ChatResult(
			"## Review\nHTTP 403 provider.auth insufficient allowance\nNo issue.",
			reasoning_tokens=24,
			finish_reason="stop",
			cost=0.02,
		)

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	body = (review / "review.md").read_text()
	assert "provider.auth" in body
	assert "key BAYLEAF_API_KEY</sub>" in body
	assert "24 reasoning tokens" in body
	assert [(name, alias) for name, alias, _ in calls] == [("BAYLEAF_API_KEY", "pro")]
	assert rb.CI_BANNERS["failed"] in calls[-1][2][0]["content"]


def test_403_on_pro_fails_over_to_next_key(bot_env, monkeypatch):
	review, _ = bot_env
	_two_keys(monkeypatch)
	calls = []

	def fake_chat(info, alias, messages, **kwargs):
		calls.append((info.name, alias, list(messages)))
		if info.name == "BAYLEAF_API_KEY" and alias == "pro":
			raise rb.ChatError("HTTP 403: daily ceiling", auth=True)
		return rb.ChatResult("ok", reasoning_tokens=1)

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	assert [(name, alias) for name, alias, _ in calls] == [
		("BAYLEAF_API_KEY", "pro"),
		("BAYLEAF_API_KEY_1", "pro"),
	]
	assert calls[1][2] == calls[0][2]
	assert "key BAYLEAF_API_KEY_1</sub>" in (review / "review.md").read_text()


def test_all_keys_exhausted_skips_chat(bot_env, monkeypatch):
	review, _ = bot_env
	monkeypatch.setattr(
		rb, "query_usage", lambda name, key, **k: rb.KeyInfo(name, key, 0.0, exhausted=True)
	)
	monkeypatch.setattr(
		rb, "chat_completion", lambda *a, **k: pytest.fail("chat must not be called")
	)
	rb.run()
	assert "all configured keys are exhausted" in (review / "review.md").read_text()


def test_no_keys_reports_clear_notice(bot_env, monkeypatch):
	review, _ = bot_env
	monkeypatch.delenv("BAYLEAF_API_KEY", raising=False)
	monkeypatch.delenv("BAYLEAF_API_KEY_1", raising=False)
	rb.run()
	assert "no valid BAYLEAF_API_KEY* secrets" in (review / "review.md").read_text()


def test_failure_lists_every_attempted_key(bot_env, monkeypatch):
	review, _ = bot_env
	_two_keys(monkeypatch)

	def fake_chat(info, alias, prompt, **kwargs):
		raise rb.ChatError(f"HTTP 403: {info.name} ceiling", auth=True)

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	body = (review / "review.md").read_text()
	assert "BAYLEAF_API_KEY (pro): HTTP 403" in body
	assert "BAYLEAF_API_KEY_1 (pro): HTTP 403" in body


def test_pro_ineligible_falls_back_to_flash(bot_env, monkeypatch):
	review, _ = bot_env
	keys = {
		"BAYLEAF_API_KEY": rb.KeyInfo("BAYLEAF_API_KEY", "a", 0.2),
		"BAYLEAF_API_KEY_1": rb.KeyInfo("BAYLEAF_API_KEY_1", "b", 0.1),
	}
	monkeypatch.setattr(rb, "query_usage", lambda name, key, **k: keys[name])
	calls = []

	def fake_chat(info, alias, messages, **kwargs):
		calls.append((info.name, alias))
		return rb.ChatResult("ok", reasoning_tokens=1)

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	assert calls == [("BAYLEAF_API_KEY", "flash")]
	assert "flash (low)" in (review / "review.md").read_text()


def test_tool_calls_execute_before_final_review(bot_env, monkeypatch):
	review, _ = bot_env
	_two_keys(monkeypatch)
	calls = []
	responses = [
		rb.ChatResult(
			"",
			tool_calls=[
				{
					"id": "call_1",
					"type": "function",
					"function": {"name": "read_file", "arguments": json.dumps({"path": "b.py"})},
				}
			],
		),
		rb.ChatResult("final review", reasoning_tokens=5),
	]

	def fake_chat(info, alias, messages, **kwargs):
		calls.append((alias, kwargs.get("tools"), [dict(m) for m in messages]))
		return responses.pop(0)

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	body = (review / "review.md").read_text()
	assert "final review" in body
	assert "1 tool call" in body
	assert calls[0][1] is rb.REVIEW_TOOLS
	assert len(calls[1][2]) == 3
	tool_msg = calls[1][2][2]
	assert tool_msg["role"] == "tool"
	assert tool_msg["tool_call_id"] == "call_1"
	assert "# b.py (lines 1-1 of 1)" in tool_msg["content"]


@pytest.mark.parametrize("status", ["passed", "failed", "running", "unavailable"])
def test_ci_banner_is_always_in_prompt(bot_env, monkeypatch, status):
	review, _ = bot_env
	(review / "ci-status.txt").write_text(status + "\n")
	_two_keys(monkeypatch)
	prompts = []

	def fake_chat(info, alias, messages, **kwargs):
		prompts.append(messages[0]["content"])
		return rb.ChatResult("ok")

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	assert any(rb.CI_BANNERS[status] in prompt for prompt in prompts)


def test_200_classified_by_status_not_prose(monkeypatch):
	payload = {
		"choices": [{"message": {"content": "403 provider.auth"}, "finish_reason": "stop"}],
		"usage": {"completion_tokens_details": {"reasoning_tokens": 99}, "cost": 0.1},
	}
	monkeypatch.setattr(rb.urllib.request, "urlopen", lambda req, timeout=None: _response(payload))
	result = rb.chat_completion(rb.KeyInfo("n", "k"), "pro", "prompt")
	assert "provider.auth" in result.text
	assert result.reasoning_tokens == 99
	assert result.cost == 0.1


def test_403_status_raises_auth_error(monkeypatch):
	monkeypatch.setattr(
		rb.urllib.request,
		"urlopen",
		lambda req, timeout=None: (_ for _ in ()).throw(_http_error(403)),
	)
	with pytest.raises(rb.ChatError) as caught:
		rb.chat_completion(rb.KeyInfo("n", "k"), "pro", "prompt")
	assert caught.value.auth


def test_503_then_200_retries(monkeypatch):
	responses = [_http_error(503), _response({"choices": [{"message": {"content": "ok"}}]})]
	monkeypatch.setattr(
		rb.urllib.request,
		"urlopen",
		lambda req, timeout=None: (
			responses.pop(0)
			if not isinstance(responses[0], Exception)
			else (_ for _ in ()).throw(responses.pop(0))
		),
	)
	monkeypatch.setattr(rb.time, "sleep", lambda seconds: None)
	result = rb.chat_completion(rb.KeyInfo("n", "k"), "pro", "prompt")
	assert result.text == "ok"


def test_empty_response_body_retries_same_key(monkeypatch):
	responses = [
		_response({"choices": []}),
		_response({"choices": [{"message": {"content": "ok"}}]}),
	]
	calls = []

	def fake(req, timeout=None):
		calls.append(req)
		return responses.pop(0)

	monkeypatch.setattr(rb.urllib.request, "urlopen", fake)
	monkeypatch.setattr(rb.time, "sleep", lambda seconds: None)
	result = rb.chat_completion(rb.KeyInfo("n", "k"), "pro", "prompt")
	assert result.text == "ok"
	assert len(calls) == 2


def test_empty_response_body_exhausts_retries(monkeypatch):
	monkeypatch.setattr(
		rb.urllib.request,
		"urlopen",
		lambda req, timeout=None: _response({"choices": []}),
	)
	monkeypatch.setattr(rb.time, "sleep", lambda seconds: None)
	with pytest.raises(rb.ChatError) as caught:
		rb.chat_completion(rb.KeyInfo("n", "k"), "pro", "prompt")
	assert caught.value.retryable
	assert "empty response body" in caught.value.message


def test_reasoning_payload_shape(monkeypatch):
	captured = []

	def fake(req, timeout=None):
		captured.append(json.loads(req.data))
		return _response({"choices": [{"message": {"content": "ok"}}]})

	monkeypatch.setattr(rb.urllib.request, "urlopen", fake)
	rb.chat_completion(rb.KeyInfo("n", "k"), "pro", "prompt")
	assert captured[0]["reasoning"] == {"effort": "xhigh"}
	assert captured[0]["model"] == "openrouter:deepseek/deepseek-v4-pro"


def test_redact_secrets_masks_credentials():
	secrets = ["sk-bayleaf-grant-abcdef0123456789", "ghp_" + "a" * 36]
	text = " ".join(secrets) + " Bearer abc.def-ghi123 MY_API_KEY=hunter2 plain line"
	out = rb.redact_secrets(text)
	for secret in [*secrets, "hunter2"]:
		assert secret not in out
	assert "MY_API_KEY=[REDACTED]" in out
	assert "plain line" in out


def test_429_with_credit_prose_still_retries(monkeypatch):
	responses = [
		_http_error(429, b'{"error":"quota exceeded, retry later"}'),
		_response({"choices": [{"message": {"content": "ok"}}]}),
	]
	calls = []

	def fake_urlopen(req, timeout=None):
		calls.append(req)
		item = responses.pop(0)
		if isinstance(item, Exception):
			raise item
		return item

	monkeypatch.setattr(rb.urllib.request, "urlopen", fake_urlopen)
	monkeypatch.setattr(rb.time, "sleep", lambda seconds: None)
	result = rb.chat_completion(rb.KeyInfo("n", "k"), "pro", "prompt")
	assert result.text == "ok"
	assert len(calls) == 2


def test_400_with_credit_prose_is_not_classified_as_auth_or_credits(monkeypatch):
	monkeypatch.setattr(
		rb.urllib.request,
		"urlopen",
		lambda req, timeout=None: (_ for _ in ()).throw(
			_http_error(400, b'{"error":"quota exceeded"}')
		),
	)
	with pytest.raises(rb.ChatError) as caught:
		rb.chat_completion(rb.KeyInfo("n", "k"), "pro", "prompt")
	assert not caught.value.auth
	assert not caught.value.credits
	assert not caught.value.retryable


def test_402_status_raises_credit_error(monkeypatch):
	monkeypatch.setattr(
		rb.urllib.request,
		"urlopen",
		lambda req, timeout=None: (_ for _ in ()).throw(_http_error(402)),
	)
	with pytest.raises(rb.ChatError) as caught:
		rb.chat_completion(rb.KeyInfo("n", "k"), "pro", "prompt")
	assert caught.value.credits
	assert not caught.value.auth


def test_auth_failed_key_is_not_retried_on_flash(bot_env, monkeypatch):
	review, _ = bot_env
	_two_keys(monkeypatch)
	calls = []

	def fake_chat(info, alias, messages, **kwargs):
		calls.append((info.name, alias))
		raise rb.ChatError("HTTP 401: invalid key", auth=True)

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	assert calls == [("BAYLEAF_API_KEY", "pro"), ("BAYLEAF_API_KEY_1", "pro")]
	body = (review / "review.md").read_text()
	assert "BAYLEAF_API_KEY (pro): HTTP 401" in body
	assert "BAYLEAF_API_KEY (flash)" not in body


def test_mid_session_failover_preserves_tool_call_history(bot_env, monkeypatch):
	review, _ = bot_env
	_two_keys(monkeypatch)
	calls = []
	tool_result = rb.ChatResult(
		"",
		tool_calls=[
			{
				"id": "call_1",
				"type": "function",
				"function": {"name": "read_file", "arguments": json.dumps({"path": "b.py"})},
			}
		],
	)

	def fake_chat(info, alias, messages, **kwargs):
		calls.append((info.name, alias, [dict(m) for m in messages], kwargs.get("tools")))
		if len(calls) == 1:
			return tool_result
		if len(calls) == 2:
			raise rb.ChatError("HTTP 401: expired key", auth=True)
		return rb.ChatResult("final review", reasoning_tokens=1)

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	assert [(name, alias) for name, alias, _, _ in calls] == [
		("BAYLEAF_API_KEY", "pro"),
		("BAYLEAF_API_KEY", "pro"),
		("BAYLEAF_API_KEY_1", "pro"),
	]
	recovered_messages = calls[2][2]
	assert [message["role"] for message in recovered_messages] == ["user", "assistant", "tool"]
	assert recovered_messages[1]["tool_calls"][0]["id"] == "call_1"
	assert recovered_messages[2]["tool_call_id"] == "call_1"
	assert "# b.py (lines 1-1 of 1)" in recovered_messages[2]["content"]
	assert "final review" in (review / "review.md").read_text()


def test_tool_call_budget_disables_tools_and_prompts_final_review():
	class DummyExecutor:
		def __init__(self):
			self.calls = []

		def execute(self, name, raw_arguments):
			self.calls.append((name, raw_arguments))
			return "tool output"

	executor = DummyExecutor()
	calls = []

	def fake_call(info, alias, messages, tools=None):
		calls.append((tools, [dict(m) for m in messages]))
		if len(calls) == 1:
			return rb.ChatResult(
				"",
				tool_calls=[
					{
						"id": "call_1",
						"type": "function",
						"function": {"name": "read_file", "arguments": '{"path": "b.py"}'},
					}
				],
			)
		return rb.ChatResult("final review after budget", reasoning_tokens=1)

	outcome = rb.run_review_session(
		[rb.KeyInfo("KEY", "v", 5.0)],
		"prompt",
		executor,
		max_tool_rounds=1,
		call_fn=fake_call,
	)
	assert outcome.text == "final review after budget"
	assert len(executor.calls) == 1
	assert calls[0][0] is rb.REVIEW_TOOLS
	assert calls[1][0] is None
	assert [message["role"] for message in calls[1][1]] == [
		"user",
		"assistant",
		"tool",
		"user",
	]
	assert "Tool-call budget reached" in calls[1][1][-1]["content"]


def test_length_finish_reason_continues_once_and_joins_parts():
	calls = []

	class DummyExecutor:
		def execute(self, name, raw_arguments):
			raise AssertionError("no tools expected")

	def fake_call(info, alias, messages, tools=None):
		calls.append([dict(m) for m in messages])
		if len(calls) == 1:
			return rb.ChatResult("Part 1", finish_reason="length")
		return rb.ChatResult("Part 2", finish_reason="length")

	outcome = rb.run_review_session(
		[rb.KeyInfo("KEY", "v", 5.0)],
		"prompt",
		DummyExecutor(),
		call_fn=fake_call,
	)
	assert outcome.text == "Part 1\nPart 2"
	assert len(calls) == 2
	assert [message["role"] for message in calls[1]] == ["user", "assistant", "user"]
	assert calls[1][1]["content"] == "Part 1"
	assert "cut off by the output token limit" in calls[1][2]["content"]


def test_credit_failure_downgrades_to_flash_on_next_key():
	calls = []

	class DummyExecutor:
		def execute(self, name, raw_arguments):
			raise AssertionError("no tools expected")

	def fake_call(info, alias, messages, tools=None):
		calls.append((info.name, alias))
		if alias == "pro":
			raise rb.ChatError("HTTP 402: out of credits", credits=True)
		return rb.ChatResult("flash review", reasoning_tokens=1)

	outcome = rb.run_review_session(
		[rb.KeyInfo("KEY_A", "a", 5.0), rb.KeyInfo("KEY_B", "b", 0.2)],
		"prompt",
		DummyExecutor(),
		call_fn=fake_call,
	)
	assert outcome.text == "flash review"
	assert calls == [("KEY_A", "pro"), ("KEY_B", "flash")]
	assert outcome.models_used == ["flash (low)"]
	assert len(outcome.attempts) == 1


@pytest.fixture
def tool_executor(tmp_path, monkeypatch):
	(tmp_path / "a.py").write_text("line one\nline two\nline three\n")
	(tmp_path / "b.py").write_text("# b\n")
	monkeypatch.setattr(rb.prc, "_tracked_files", lambda workspace: {"a.py", "b.py"})
	return rb.ToolExecutor(str(tmp_path), already_provided_full={"a.py"})


def test_tool_executor_read_file_returns_requested_range(tool_executor):
	out = tool_executor.execute("read_file", {"path": "b.py", "start_line": 1, "end_line": 1})
	assert "# b.py (lines 1-1 of 1)" in out
	assert "1: # b" in out


def test_tool_executor_already_provided_guard_normalizes_dotted_path(tool_executor):
	out = tool_executor.execute("read_file", {"path": "./a.py"})
	assert "already provided in full" in out
	assert "line one" not in out


def test_tool_executor_rejects_unsafe_and_untracked_paths(tool_executor):
	assert "not an accessible" in tool_executor.execute("read_file", {"path": "../outside.py"})
	assert "not an accessible" in tool_executor.execute("read_file", {"path": "untracked.py"})


def test_tool_executor_rejects_non_string_or_malformed_arguments(tool_executor):
	assert "must be a JSON object or string" in tool_executor.execute("read_file", None)
	assert "must be a JSON object or string" in tool_executor.execute("read_file", 123)
	assert "invalid JSON tool arguments" in tool_executor.execute("read_file", "{not json")


def test_tool_executor_search_bounds_results_without_per_file_max_count(tool_executor, monkeypatch):
	seen_commands = []

	def fake_run(cmd, stdout=None, stderr=None, check=False, timeout=15):
		seen_commands.append(cmd)
		stdout.write(b"a.py:1:match\na.py:2:match\nb.py:1:match\n")
		return type("Run", (), {"returncode": 0, "stderr": b""})()

	monkeypatch.setattr(rb.subprocess, "run", fake_run)
	out = tool_executor.execute("search_code", {"query": "match", "max_results": 2})
	assert "--max-count" not in seen_commands[0]
	assert out.splitlines()[:2] == ["a.py:1:match", "a.py:2:match"]
	assert "more matches omitted" in out
	assert "b.py:1:match" not in out


def test_tool_executor_list_files_and_unknown_tool(tool_executor):
	files = tool_executor.execute("list_files", {})
	assert files.splitlines() == ["a.py", "b.py"]
	assert "unknown tool" in tool_executor.execute("delete_file", {})
