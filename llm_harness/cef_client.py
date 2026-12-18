"""Client for CEF 24B: System One's interface over an OpenAI-style chat endpoint.

``CefClient.system_one(state, questions)`` returns a ``systemone.Response``, so the
policy and decision strategies use it unchanged. The state and typed questions are
sent as one chat turn, with the map image (``vision.IMAGE_KEY``) as an image part when
the state has one, and the model is asked to reply with JSON answers.

A chat reply carries no answer distribution, so ``confidence`` is always ``None``. A
reply that does not parse leaves ``answers`` empty, which the decision strategies treat
as an invalid answer and fall back from.

The endpoint shape, URL, model id and key variable are provisional until plan decision
D1 is settled. The key is read from ``CEF_API_KEY`` and is never logged or put in an
exception message.
"""

import json
import os
import random
import time
import urllib.error
from typing import Any

from llm_harness.systemone import (
	RETRY_STATUSES,
	Response,
	SystemOneError,
	_error_from,
	_post,
	_retry_after,
)
from llm_harness.vision import IMAGE_KEY

ENV_KEY = "CEF_API_KEY"
ENV_BASE_URL = "CEF_BASE_URL"
ENV_MODEL = "CEF_MODEL"

SYSTEM_PROMPT = (
	"You are an agent playing Neural MMO. You get your current state as JSON and one or "
	"more questions. Each question is a choice: pick exactly one key from its "
	'"criteria". Reply with only a JSON object mapping each question name to '
	'{"choice": "<criterion key>"}, and no other text.'
)
IMAGE_NOTE = (
	" Your 15x15 local map is the attached image, not text; state.map.legend gives its colours."
)


class CefClient:
	"""Calls ``POST {base_url}/chat/completions`` and returns typed answers.

	``transport`` is the same test seam as ``SystemOneClient``'s:
	``(url, headers, payload, timeout) -> (status, body, headers)``.
	"""

	def __init__(
		self,
		api_key: str | None = None,
		*,
		base_url: str | None = None,
		model: str | None = None,
		timeout: float = 60.0,
		max_retries: int = 3,
		backoff: float = 0.5,
		max_tokens: int = 512,
		transport: Any = None,
	) -> None:
		key = api_key if api_key is not None else os.environ.get(ENV_KEY, "")
		if not key and transport is None:
			raise SystemOneError(f"{ENV_KEY} is not set; export it or pass api_key= to CefClient")
		self.base_url = (base_url or os.environ.get(ENV_BASE_URL, "")).rstrip("/")
		self.model = model or os.environ.get(ENV_MODEL, "")
		if not self.base_url or not self.model:
			raise SystemOneError(
				f"CefClient needs an endpoint and a model: set {ENV_BASE_URL} and {ENV_MODEL}, "
				"or pass base_url= and model="
			)
		self.timeout = timeout
		self.max_retries = max(0, int(max_retries))
		self.backoff = backoff
		self.max_tokens = max_tokens
		self._api_key = key
		self._transport = transport or _post

	def system_one(self, state: dict, questions: dict[str, dict]) -> Response:
		"""Ask every question about one ``state`` in a single chat turn."""
		if not questions:
			raise SystemOneError("questions must contain at least one question")
		body = {
			"model": self.model,
			"max_tokens": self.max_tokens,
			"messages": build_messages(state, questions),
		}
		payload = json.dumps(body).encode()
		url = f"{self.base_url}/chat/completions"
		headers = {
			"Authorization": f"Bearer {self._api_key}",
			"Content-Type": "application/json",
			"Accept": "application/json",
		}

		last_error: SystemOneError | None = None
		for attempt in range(self.max_retries + 1):
			started = time.perf_counter()
			try:
				status, raw, response_headers = self._transport(url, headers, payload, self.timeout)
			except urllib.error.URLError as exc:
				last_error = SystemOneError(f"could not reach {url}: {exc.reason}")
			else:
				latency_ms = (time.perf_counter() - started) * 1000
				if status == 200:
					return _parse_chat(raw, latency_ms, questions)
				last_error = _error_from(status, raw, _retry_after(response_headers))
				if status not in RETRY_STATUSES:
					raise last_error
			if attempt < self.max_retries:
				time.sleep(self._delay(attempt, last_error))

		assert last_error is not None
		raise last_error

	def _delay(self, attempt: int, error: SystemOneError) -> float:
		if error.retry_after is not None:
			return error.retry_after
		if self.backoff <= 0:
			return 0.0
		return self.backoff * (2**attempt) + random.uniform(0, 0.1)


def build_messages(state: dict, questions: dict[str, dict]) -> list[dict]:
	"""The system and user messages for one decision; the image, if any, leads the user turn."""
	text_state = {key: value for key, value in state.items() if key != IMAGE_KEY}
	image = state.get(IMAGE_KEY)
	text = (
		f"State:\n{json.dumps(text_state, separators=(',', ':'))}\n\n"
		f"Questions:\n{json.dumps(questions, separators=(',', ':'))}"
	)
	if image is None:
		return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
	user = [{"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": text}]
	return [
		{"role": "system", "content": SYSTEM_PROMPT + IMAGE_NOTE},
		{"role": "user", "content": user},
	]


def parse_answers(text: str, questions: dict[str, dict]) -> dict[str, dict]:
	"""Turn the model's reply into System One-shaped answers, dropping what does not parse."""
	start, end = text.find("{"), text.rfind("}")
	try:
		data = json.loads(text[start : end + 1]) if 0 <= start < end else {}
	except json.JSONDecodeError:
		data = {}
	answers = {}
	for name in questions:
		value = data.get(name) if isinstance(data, dict) else None
		choice = value.get("choice") if isinstance(value, dict) else value
		if isinstance(choice, str):
			answers[name] = {"type": "choice", "choice": choice}
	return answers


def _parse_chat(body: bytes, latency_ms: float, questions: dict[str, dict]) -> Response:
	try:
		data = json.loads(body)
		content = data["choices"][0]["message"]["content"]
	except (json.JSONDecodeError, TypeError, KeyError, IndexError) as exc:
		raise SystemOneError(f"response was not a chat completion: {body[:200]!r}") from exc
	usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
	return Response(
		model=str(data.get("model", "")),
		answers=parse_answers(str(content or ""), questions),
		input_tokens=int(usage.get("prompt_tokens", 0) or 0),
		output_tokens=int(usage.get("completion_tokens", 0) or 0),
		latency_ms=latency_ms,
	)
