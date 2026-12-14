"""Thin Anthropic / OpenAI-compatible / Ollama HTTP clients."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_OLLAMA_CHAT = "http://localhost:11434/v1/chat/completions"
DEFAULT_OLLAMA_EMBED = "http://localhost:11434/v1/embeddings"

_RETRY_BACKOFFS = (0.5, 1.0)


@dataclass
class ChatResult:
	"""Duck-typed match for ``memory_layer.protocols.ChatResult``."""

	text: str
	usage: dict


def _post_json(url: str, headers: dict, payload: dict, timeout: float) -> dict:
	"""POST JSON with two retries on transient network / 429 / 5xx errors."""
	body = json.dumps(payload).encode()
	last_error: Exception | None = None
	attempts = 1 + len(_RETRY_BACKOFFS)
	for attempt in range(attempts):
		request = urllib.request.Request(url, data=body, headers=headers, method="POST")
		try:
			with urllib.request.urlopen(request, timeout=timeout) as response:
				return json.loads(response.read().decode())
		except urllib.error.HTTPError as exc:
			detail = exc.read().decode("utf-8", "replace")[:500]
			last_error = RuntimeError(f"HTTP {exc.code} from {url}: {detail}")
			if exc.code not in {429, 500, 502, 503, 504} or attempt >= attempts - 1:
				raise last_error from exc
		except (urllib.error.URLError, TimeoutError, OSError) as exc:
			last_error = RuntimeError(f"network error from {url}: {exc}")
			if attempt >= attempts - 1:
				raise last_error from exc
		time.sleep(_RETRY_BACKOFFS[attempt])
	assert last_error is not None
	raise last_error


@dataclass
class OpenAIChat:
	"""OpenAI-compatible chat completions (Ollama by default)."""

	url: str = DEFAULT_OLLAMA_CHAT
	model: str = "llama3.1:8b"
	api_key: str = ""
	timeout: float = 60.0

	def __post_init__(self) -> None:
		if not self.api_key:
			self.api_key = os.environ.get("OPENAI_API_KEY", "")

	def complete(self, *, system: str, user: str) -> ChatResult:
		payload = {
			"model": self.model,
			"temperature": 0.3,
			"messages": [
				{"role": "system", "content": system},
				{"role": "user", "content": user},
			],
		}
		headers = {"Content-Type": "application/json"}
		if self.api_key:
			headers["Authorization"] = f"Bearer {self.api_key}"
		data = _post_json(self.url, headers, payload, self.timeout)
		content = data["choices"][0]["message"]["content"]
		return ChatResult(text=str(content), usage=dict(data.get("usage") or {}))


@dataclass
class AnthropicChat:
	"""Anthropic Messages API client for insight synthesis."""

	url: str = ANTHROPIC_URL
	model: str = "claude-haiku-5-5"
	api_key: str = ""
	timeout: float = 60.0

	def __post_init__(self) -> None:
		if not self.api_key:
			self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")

	def complete(self, *, system: str, user: str) -> ChatResult:
		if not self.api_key:
			raise RuntimeError("ANTHROPIC_API_KEY is not set")
		payload = {
			"model": self.model,
			"max_tokens": 512,
			"thinking": {"type": "disabled"},
			"output_config": {"effort": "low"},
			"system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
			"messages": [{"role": "user", "content": user}],
		}
		headers = {
			"Content-Type": "application/json",
			"anthropic-version": ANTHROPIC_VERSION,
			"x-api-key": self.api_key,
		}
		data = _post_json(self.url, headers, payload, self.timeout)
		parts = data.get("content") or []
		text = "\n".join(
			p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text"
		).strip()
		usage = data.get("usage") or {}
		return ChatResult(
			text=text,
			usage={
				"input_tokens": usage.get("input_tokens", 0),
				"output_tokens": usage.get("output_tokens", 0),
				"cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0),
				"cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
			},
		)


@dataclass
class HttpEmbedder:
	"""OpenAI-compatible embeddings endpoint (Ollama by default)."""

	url: str = DEFAULT_OLLAMA_EMBED
	model: str = "nomic-embed-text"
	api_key: str = ""
	timeout: float = 60.0

	def __post_init__(self) -> None:
		if not self.api_key:
			self.api_key = os.environ.get("OPENAI_API_KEY", "")

	def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
		headers = {"Content-Type": "application/json"}
		if self.api_key:
			headers["Authorization"] = f"Bearer {self.api_key}"
		payload = {"model": self.model, "input": list(texts)}
		data = _post_json(self.url, headers, payload, self.timeout)
		rows = data.get("data") or []
		out: list[tuple[float, ...]] = []
		for row in sorted(rows, key=lambda item: int(item.get("index", 0))):
			out.append(tuple(float(x) for x in row["embedding"]))
		if len(out) != len(texts):
			raise RuntimeError(f"embed returned {len(out)} vectors for {len(texts)} texts")
		return out


def make_chat_client(adapter: str = "anthropic"):
	"""Construct a concrete chat client for the given adapter name."""
	if adapter == "openai":
		return OpenAIChat()
	if adapter == "anthropic":
		return AnthropicChat()
	raise ValueError(f"unknown chat adapter {adapter!r}; use 'openai' or 'anthropic'")
