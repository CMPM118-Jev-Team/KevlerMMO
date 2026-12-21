import json
import urllib.error

import pytest

from llm_harness.cef_client import CefClient
from llm_harness.systemone import SystemOneError
from llm_harness.vision import IMAGE_KEY

STATE = {"you": {"health": 100}, "map": {"image": "attached"}}
IMAGE = "data:image/png;base64,AA=="
QUESTIONS = {
	"plan": {"type": "choice", "instructions": "Pick.", "criteria": {"drink": "D", "eat": "E"}}
}
ANSWER = {"type": "choice", "choice": "drink", "probabilities": {"drink": 0.8}, "confidence": 0.6}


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


def ok(input_tokens=154, wrapped=True):
	result = {
		"model": "clef",
		"answers": {"plan": ANSWER},
		"usage": {"input_tokens": input_tokens, "output_tokens": 0},
	}
	body = {"result": result, "success": True, "errors": [], "messages": []} if wrapped else result
	return (200, json.dumps(body).encode(), {})


def client(transport, **kwargs):
	return CefClient("test-key", account_id="acct", transport=transport, backoff=0.0, **kwargs)


def test_image_moves_from_the_state_into_images():
	transport = FakeTransport(ok())
	client(transport).system_one({**STATE, IMAGE_KEY: IMAGE}, QUESTIONS)

	body = transport.calls[0]["body"]
	assert body["images"] == [IMAGE]
	assert IMAGE_KEY not in body["state"]
	assert body["state"] == STATE
	assert body["questions"] == QUESTIONS
	assert body["model"] == "clef"


def test_a_text_state_sends_no_images():
	transport = FakeTransport(ok())
	client(transport).system_one(STATE, QUESTIONS)

	assert "images" not in transport.calls[0]["body"]


def test_posts_to_the_workers_ai_route_with_a_bearer_token():
	transport = FakeTransport(ok())
	client(transport, model="clef-flash").system_one(STATE, QUESTIONS)

	call = transport.calls[0]
	assert call["url"] == (
		"https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef-flash"
	)
	assert call["headers"]["Authorization"] == "Bearer test-key"
	assert call["body"]["model"] == "clef-flash"


@pytest.mark.parametrize("wrapped", [True, False])
def test_parses_answers_confidence_and_usage(wrapped):
	response = client(FakeTransport(ok(input_tokens=321, wrapped=wrapped))).system_one(
		STATE, QUESTIONS
	)

	assert response.model == "clef"
	assert response.choice("plan") == "drink"
	assert response.confidence("plan") == 0.6
	assert response.input_tokens == 321
	assert response.output_tokens == 0


def test_an_unsuccessful_envelope_raises_with_cloudflares_message():
	body = {"result": None, "success": False, "errors": [{"code": 5006, "message": "bad model"}]}
	transport = FakeTransport((200, json.dumps(body).encode(), {}))
	with pytest.raises(SystemOneError, match="bad model"):
		client(transport).system_one(STATE, QUESTIONS)


def test_a_body_without_answers_raises():
	transport = FakeTransport((200, b'{"result": {"model": "clef"}, "success": true}', {}))
	with pytest.raises(SystemOneError, match="no answers"):
		client(transport).system_one(STATE, QUESTIONS)


def test_retries_a_503_then_succeeds():
	transport = FakeTransport((503, b"busy", {}), ok())
	assert client(transport).system_one(STATE, QUESTIONS).choice("plan") == "drink"
	assert len(transport.calls) == 2


def test_does_not_retry_a_400_and_names_cloudflares_error():
	body = {"success": False, "errors": [{"code": 7003, "message": "image too large"}]}
	transport = FakeTransport((400, json.dumps(body).encode(), {}), ok())
	with pytest.raises(SystemOneError, match="image too large"):
		client(transport).system_one(STATE, QUESTIONS)
	assert len(transport.calls) == 1


def test_network_failure_message_does_not_leak_the_key():
	transport = FakeTransport(urllib.error.URLError("timeout"))
	with pytest.raises(SystemOneError) as caught:
		client(transport, max_retries=0).system_one(STATE, QUESTIONS)
	assert "test-key" not in str(caught.value)


def test_missing_token_or_account_fail_before_any_call(monkeypatch):
	monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
	monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
	with pytest.raises(SystemOneError, match="CLOUDFLARE_API_TOKEN"):
		CefClient(account_id="acct")
	with pytest.raises(SystemOneError, match="CLOUDFLARE_ACCOUNT_ID"):
		CefClient("k")


def test_token_and_account_can_come_from_the_environment(monkeypatch):
	monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "env-token")
	monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "env-acct")
	transport = FakeTransport(ok())
	CefClient(transport=transport).system_one(STATE, QUESTIONS)

	assert "/accounts/env-acct/" in transport.calls[0]["url"]
	assert transport.calls[0]["headers"]["Authorization"] == "Bearer env-token"


def test_empty_questions_are_rejected_before_any_call():
	transport = FakeTransport()
	with pytest.raises(SystemOneError, match="at least one question"):
		client(transport).system_one(STATE, {})
	assert transport.calls == []
