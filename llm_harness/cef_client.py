"""Client for Cloudflare's Clef ("CEF"): a System One decision model that also takes images.

``CefClient.system_one(state, questions)`` returns a ``systemone.Response``, so the
policy and decision strategies use it unchanged. Clef speaks the System One protocol
(``model``, ``state``, typed ``questions``) on the Workers AI route, so answers carry
the same probabilities and confidence as Jev's. A map image under ``vision.IMAGE_KEY``
is moved out of the state into the request's ``images`` list.

The response shape (``{"result": {...}, "success": ...}``) comes from a third-party
test, not Cloudflare's own docs, so an unwrapped body is accepted as well. The token
is read from ``CLOUDFLARE_API_TOKEN`` and is never logged or put in an error message.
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
	_parse,
	_post,
	_retry_after,
)
from llm_harness.vision import IMAGE_KEY

ENV_TOKEN = "CLOUDFLARE_API_TOKEN"
ENV_ACCOUNT = "CLOUDFLARE_ACCOUNT_ID"
DEFAULT_BASE_URL = "https://api.cloudflare.com/client/v4"
DEFAULT_MODEL = "clef"


class CefClient:
	"""Calls ``POST {base_url}/accounts/{account}/ai/run/@cf/cloudflare/{model}``.

	``transport`` is the same test seam as ``SystemOneClient``'s:
	``(url, headers, payload, timeout) -> (status, body, headers)``.
	"""

	def __init__(
		self,
		api_key: str | None = None,
		*,
		account_id: str | None = None,
		model: str | None = None,
		base_url: str = DEFAULT_BASE_URL,
		timeout: float = 60.0,
		max_retries: int = 3,
		backoff: float = 0.5,
		transport: Any = None,
	) -> None:
		key = api_key if api_key is not None else os.environ.get(ENV_TOKEN, "")
		if not key and transport is None:
			raise SystemOneError(f"{ENV_TOKEN} is not set; export it or pass api_key= to CefClient")
		self.account_id = account_id or os.environ.get(ENV_ACCOUNT, "")
		if not self.account_id:
			raise SystemOneError(f"{ENV_ACCOUNT} is not set; export it or pass account_id=")
		self.model = model or DEFAULT_MODEL
		self.base_url = base_url.rstrip("/")
		self.timeout = timeout
		self.max_retries = max(0, int(max_retries))
		self.backoff = backoff
		self._api_key = key
		self._transport = transport or _post

	@property
	def url(self) -> str:
		"""The Workers AI route for this account and model."""
		return f"{self.base_url}/accounts/{self.account_id}/ai/run/@cf/cloudflare/{self.model}"

	def system_one(self, state: dict, questions: dict[str, dict]) -> Response:
		"""Ask every question about one ``state`` in a single request."""
		if not questions:
			raise SystemOneError("questions must contain at least one question")
		payload = json.dumps(build_payload(self.model, state, questions)).encode()
		url = self.url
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
					return parse_result(raw, latency_ms)
				last_error = _cloudflare_error(status, raw, _retry_after(response_headers))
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


def build_payload(model: str, state: dict, questions: dict[str, dict]) -> dict:
	"""The request body; a map image moves from the state into ``images``."""
	text_state = {key: value for key, value in state.items() if key != IMAGE_KEY}
	body: dict[str, Any] = {"model": model}
	if IMAGE_KEY in state:
		body["images"] = [state[IMAGE_KEY]]
	body["state"] = text_state
	body["questions"] = questions
	return body


def parse_result(body: bytes, latency_ms: float) -> Response:
	"""Unwrap Cloudflare's ``{"result": ...}`` envelope and parse it as System One."""
	try:
		data = json.loads(body)
	except (json.JSONDecodeError, TypeError) as exc:
		raise SystemOneError(f"response was not JSON: {body[:200]!r}") from exc
	if isinstance(data, dict) and data.get("success") is False:
		raise _cloudflare_error(200, body)
	inner = data.get("result", data) if isinstance(data, dict) else data
	return _parse(json.dumps(inner).encode(), latency_ms)


def _cloudflare_error(status: int, body: bytes, retry_after: float | None = None) -> SystemOneError:
	"""Like ``_error_from``, but names the first message of Cloudflare's ``errors`` list."""
	error = _error_from(status, body, retry_after)
	errors = error.detail.get("errors") if isinstance(error.detail, dict) else None
	if isinstance(errors, list) and errors and isinstance(errors[0], dict):
		message = errors[0].get("message")
		if message:
			return SystemOneError(
				f"HTTP {status}: {message}",
				status=status,
				detail=error.detail,
				retry_after=retry_after,
			)
	return error
