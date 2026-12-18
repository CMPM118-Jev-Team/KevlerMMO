import json
import urllib.error

import pytest

from llm_harness.cef_client import IMAGE_NOTE, SYSTEM_PROMPT, CefClient, parse_answers
from llm_harness.systemone import SystemOneError
from llm_harness.vision import IMAGE_KEY

STATE = {"you": {"health": 100}, "map": {"image": "attached"}}
IMAGE = "data:image/png;base64,AA=="
QUESTIONS = {
	"plan": {"type": "choice", "instructions": "Pick.", "criteria": {"drink": "D", "eat": "E"}}
}


class FakeTransport:
	"""Records each request and replays canned results or exceptions."""

	def __init__(self, *results) -> None:
		self.results = list(results)
		self.calls: list[dict] = []

	def __call__(self, url, headers, payload, timeout):
		self.calls.append({"url": url, "headers": dict(headers), "body": json.loads(payload)})
		result = self.results.pop(0)
		if isinstance(result, BaseException):
			raise result
		return result


def ok(content='{"plan": {"choice": "drink"}}', prompt_tokens=300, completion_tokens=12):
	body = {
		"model": "cef-24b",
		"choices": [{"message": {"role": "assistant", "content": content}}],
		"usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
	}
	return (200, json.dumps(body).encode(), {})


def client(transport, **kwargs):
	kwargs = {"base_url": "https://cef.test/v1/", "model": "cef-24b", **kwargs}
	return CefClient("test-key", transport=transport, backoff=0.0, **kwargs)


def test_image_is_sent_as_an_image_part_not_as_text():
	transport = FakeTransport(ok())
	client(transport).system_one({**STATE, IMAGE_KEY: IMAGE}, QUESTIONS)

	call = transport.calls[0]
	assert call["url"] == "https://cef.test/v1/chat/completions"
	assert call["headers"]["Authorization"] == "Bearer test-key"
	system, user = call["body"]["messages"]
	assert system["content"] == SYSTEM_PROMPT + IMAGE_NOTE
	assert user["content"][0] == {"type": "image_url", "image_url": {"url": IMAGE}}
	assert IMAGE not in user["content"][1]["text"]
	assert '"health":100' in user["content"][1]["text"]


def test_a_text_state_sends_plain_text():
	transport = FakeTransport(ok())
	client(transport).system_one(STATE, QUESTIONS)

	system, user = transport.calls[0]["body"]["messages"]
	assert system["content"] == SYSTEM_PROMPT
	assert isinstance(user["content"], str)


def test_parses_choice_usage_and_model():
	response = client(FakeTransport(ok())).system_one(STATE, QUESTIONS)

	assert response.choice("plan") == "drink"
	assert response.confidence("plan") is None
	assert (response.model, response.input_tokens, response.output_tokens) == ("cef-24b", 300, 12)


@pytest.mark.parametrize(
	("text", "expected"),
	[
		('Sure:\n```json\n{"plan": {"choice": "eat"}}\n```', {"plan": "eat"}),
		('{"plan": "eat", "other": {"choice": "x"}}', {"plan": "eat"}),
		("I would drink.", {}),
		('{"plan": {"choice": 3}}', {}),
		("{not json}", {}),
	],
)
def test_parse_answers_tolerates_prose_and_drops_the_rest(text, expected):
	answers = parse_answers(text, QUESTIONS)
	assert {name: answer["choice"] for name, answer in answers.items()} == expected


def test_an_unparsable_reply_gives_empty_answers_not_an_error():
	response = client(FakeTransport(ok("no idea"))).system_one(STATE, QUESTIONS)
	assert response.answers == {}


def test_a_body_that_is_not_a_chat_completion_raises():
	with pytest.raises(SystemOneError, match="not a chat completion"):
		client(FakeTransport((200, b'{"answers": {}}', {}))).system_one(STATE, QUESTIONS)


def test_retries_a_503_then_succeeds():
	transport = FakeTransport((503, b"busy", {}), ok())
	assert client(transport).system_one(STATE, QUESTIONS).choice("plan") == "drink"
	assert len(transport.calls) == 2


def test_does_not_retry_a_400():
	transport = FakeTransport((400, b'{"detail": "bad image"}', {}), ok())
	with pytest.raises(SystemOneError, match="bad image"):
		client(transport).system_one(STATE, QUESTIONS)
	assert len(transport.calls) == 1


def test_network_failure_message_does_not_leak_the_key():
	transport = FakeTransport(urllib.error.URLError("timeout"))
	with pytest.raises(SystemOneError) as caught:
		client(transport, max_retries=0).system_one(STATE, QUESTIONS)
	assert "test-key" not in str(caught.value)


def test_missing_key_endpoint_or_model_fail_before_any_call(monkeypatch):
	for name in ("CEF_API_KEY", "CEF_BASE_URL", "CEF_MODEL"):
		monkeypatch.delenv(name, raising=False)
	with pytest.raises(SystemOneError, match="CEF_API_KEY"):
		CefClient(base_url="https://cef.test", model="m")
	with pytest.raises(SystemOneError, match="CEF_BASE_URL"):
		CefClient("k", model="m")
	with pytest.raises(SystemOneError, match="CEF_MODEL"):
		CefClient("k", base_url="https://cef.test")


def test_endpoint_and_model_can_come_from_the_environment(monkeypatch):
	monkeypatch.setenv("CEF_BASE_URL", "https://env.test/v1")
	monkeypatch.setenv("CEF_MODEL", "env-model")
	transport = FakeTransport(ok())
	CefClient("k", transport=transport).system_one(STATE, QUESTIONS)
	assert transport.calls[0]["url"] == "https://env.test/v1/chat/completions"
	assert transport.calls[0]["body"]["model"] == "env-model"


def test_empty_questions_are_rejected_before_any_call():
	transport = FakeTransport()
	with pytest.raises(SystemOneError, match="at least one question"):
		client(transport).system_one(STATE, {})
	assert transport.calls == []
