"""Transient retry behavior of the shared HTTP JSON helper."""

from __future__ import annotations

import http.client
import urllib.request

import pytest

import chat_clients.http as http_client


class _OkResponse:
	def __enter__(self):
		return self

	def __exit__(self, *_args):
		return False

	def read(self) -> bytes:
		return b'{"ok": true}'


def _flaky(monkeypatch, first_error: BaseException) -> list[int]:
	calls: list[int] = []

	def urlopen(_request, timeout):
		calls.append(1)
		if len(calls) == 1:
			raise first_error
		return _OkResponse()

	monkeypatch.setattr(urllib.request, "urlopen", urlopen)
	monkeypatch.setattr(http_client.time, "sleep", lambda _seconds: None)
	return calls


def test_post_json_retries_socket_read_timeout(monkeypatch):
	calls = _flaky(monkeypatch, TimeoutError("timed out"))
	assert http_client._post_json("http://example.test", {}, {}, 1.0) == {"ok": True}
	assert len(calls) == 2


def test_post_json_retries_remote_disconnected(monkeypatch):
	calls = _flaky(monkeypatch, http.client.RemoteDisconnected("closed"))
	assert http_client._post_json("http://example.test", {}, {}, 1.0) == {"ok": True}
	assert len(calls) == 2


def test_post_json_gives_up_after_repeated_timeouts(monkeypatch):
	calls: list[int] = []

	def always_timeout(_request, timeout):
		calls.append(1)
		raise TimeoutError("timed out")

	monkeypatch.setattr(urllib.request, "urlopen", always_timeout)
	monkeypatch.setattr(http_client.time, "sleep", lambda _seconds: None)
	with pytest.raises(RuntimeError, match="network error"):
		http_client._post_json("http://example.test", {}, {}, 1.0)
	assert len(calls) == 1 + len(http_client._RETRY_BACKOFFS)
