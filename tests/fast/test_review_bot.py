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
	monkeypatch.setattr(rb.prc, "cmd_pack", lambda args: rb._write(args.output, "# context\n"))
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
	responses = [
		rb.ChatResult("flash output"),
		rb.ChatResult(
			"## Review\nHTTP 403 provider.auth insufficient allowance\nNo issue.",
			reasoning_tokens=24,
			finish_reason="stop",
			cost=0.02,
		),
	]

	def fake_chat(info, alias, prompt, **kwargs):
		calls.append((info.name, alias, prompt))
		return responses.pop(0)

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	body = (review / "review.md").read_text()
	assert "provider.auth" in body
	assert "key BAYLEAF_API_KEY</sub>" in body
	assert "24 reasoning tokens" in body
	assert [alias for _, alias, _ in calls] == ["flash", "pro"]
	assert rb.CI_BANNERS["failed"] in calls[-1][2]


def test_403_on_pro_fails_over_to_next_key(bot_env, monkeypatch):
	review, _ = bot_env
	_two_keys(monkeypatch)
	calls = []

	def fake_chat(info, alias, prompt, **kwargs):
		calls.append((info.name, alias))
		if info.name == "BAYLEAF_API_KEY" and alias == "pro":
			raise rb.ChatError("HTTP 403: daily ceiling", auth=True)
		return rb.ChatResult("ok", reasoning_tokens=1)

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	assert calls == [
		("BAYLEAF_API_KEY", "flash"),
		("BAYLEAF_API_KEY", "pro"),
		("BAYLEAF_API_KEY_1", "pro"),
	]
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


def test_flash_failure_falls_back_to_tier0_tier1(bot_env, monkeypatch):
	_, temp = bot_env
	_two_keys(monkeypatch)

	def fake_chat(info, alias, prompt, **kwargs):
		if alias == "flash":
			raise rb.ChatError("HTTP 403", auth=True)
		return rb.ChatResult("ok", reasoning_tokens=1)

	monkeypatch.setattr(rb, "chat_completion", fake_chat)
	rb.run()
	assert (temp / "ranked.txt").read_text().splitlines() == ["a.py", "b.py"]


@pytest.mark.parametrize("status", ["passed", "failed", "running", "unavailable"])
def test_ci_banner_is_always_in_prompt(bot_env, monkeypatch, status):
	review, _ = bot_env
	(review / "ci-status.txt").write_text(status + "\n")
	_two_keys(monkeypatch)
	prompts = []

	def fake_chat(info, alias, prompt, **kwargs):
		prompts.append(prompt)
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
