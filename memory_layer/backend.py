"""Optional chat and embed HTTP backends (OpenAI-compatible + Anthropic)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

from memory_layer.embed import FakeEmbedder

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_OLLAMA_CHAT = "http://localhost:11434/v1/chat/completions"
DEFAULT_OLLAMA_EMBED = "http://localhost:11434/v1/embeddings"


@dataclass
class ChatResult:
	"""One chat completion result."""

	text: str
	usage: dict


class ChatBackend:
	"""Minimal chat client for insight synthesis."""

	def __init__(
		self,
		*,
		adapter: str = "openai",
		url: str = "",
		model: str = "",
		api_key: str = "",
		timeout: float = 60.0,
	) -> None:
		"""Configure adapter (``openai`` or ``anthropic``), URL, model, and key."""
		self.adapter = adapter
		self.url = url or (ANTHROPIC_URL if adapter == "anthropic" else DEFAULT_OLLAMA_CHAT)
		self.model = model or ("claude-haiku-5-5" if adapter == "anthropic" else "llama3.1:8b")
		self.api_key = api_key or (
			os.environ.get("ANTHROPIC_API_KEY", "")
			if adapter == "anthropic"
			else os.environ.get("OPENAI_API_KEY", "")
		)
		self.timeout = timeout

	def complete(self, *, system: str, user: str) -> ChatResult:
		"""Run one completion and return assistant text plus usage."""
		if self.adapter == "anthropic":
			return self._anthropic(system, user)
		return self._openai(system, user)

	def _openai(self, system: str, user: str) -> ChatResult:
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

	def _anthropic(self, system: str, user: str) -> ChatResult:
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


class HttpEmbedder:
	"""OpenAI-compatible embeddings endpoint (Ollama by default)."""

	def __init__(
		self,
		*,
		url: str = DEFAULT_OLLAMA_EMBED,
		model: str = "nomic-embed-text",
		api_key: str = "",
		timeout: float = 60.0,
	) -> None:
		self.url = url
		self.model = model
		self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
		self.timeout = timeout

	def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
		"""Embed each string via the HTTP API."""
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


def _post_json(url: str, headers: dict, payload: dict, timeout: float) -> dict:
	body = json.dumps(payload).encode()
	request = urllib.request.Request(url, data=body, headers=headers, method="POST")
	try:
		with urllib.request.urlopen(request, timeout=timeout) as response:
			return json.loads(response.read().decode())
	except urllib.error.HTTPError as exc:
		detail = exc.read().decode("utf-8", "replace")[:500]
		raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def default_embedder(*, fake: bool = False):
	"""Return a FakeEmbedder for tests, else an Ollama HTTP embedder."""
	if fake:
		return FakeEmbedder()
	return HttpEmbedder()
