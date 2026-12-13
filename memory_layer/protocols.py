"""Minimal protocols and helpers shared with injectors outside this package."""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class ChatResult:
	"""One chat completion result."""

	text: str
	usage: dict


class ChatClient(Protocol):
	"""Injected chat backend for insight synthesis."""

	def complete(self, *, system: str, user: str) -> ChatResult:
		"""Run one completion and return assistant text plus usage."""


class Embedder(Protocol):
	"""Produces one embedding vector per input string."""

	def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
		"""Return one vector per input string."""


class FakeEmbedder:
	"""Hash-based unit vectors so ranking tests need no network."""

	def __init__(self, dims: int = 32) -> None:
		self.dims = max(8, int(dims))

	def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
		"""Embed each string into a deterministic unit vector."""
		return [_hash_vec(text, self.dims) for text in texts]


@dataclass
class UsageTotals:
	"""Summed chat usage; Anthropic cache fields are separate from input_tokens."""

	jobs: int = 0
	input_tokens: int = 0
	output_tokens: int = 0
	cache_creation_input_tokens: int = 0
	cache_read_input_tokens: int = 0

	def add(self, other: UsageTotals) -> UsageTotals:
		"""Return a new total that is this plus ``other``."""
		return UsageTotals(
			jobs=self.jobs + other.jobs,
			input_tokens=self.input_tokens + other.input_tokens,
			output_tokens=self.output_tokens + other.output_tokens,
			cache_creation_input_tokens=(
				self.cache_creation_input_tokens + other.cache_creation_input_tokens
			),
			cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
		)


def add_usage(totals: UsageTotals, usage: dict[str, Any] | None) -> None:
	"""Fold one API usage dict into totals; accepts Anthropic and OpenAI keys."""
	usage = usage or {}
	totals.jobs += 1
	totals.input_tokens += _int_field(usage, "input_tokens", "prompt_tokens")
	totals.output_tokens += _int_field(usage, "output_tokens", "completion_tokens")
	totals.cache_creation_input_tokens += _int_field(usage, "cache_creation_input_tokens")
	totals.cache_read_input_tokens += _int_field(usage, "cache_read_input_tokens")


def estimate_usd(
	totals: UsageTotals,
	*,
	input_per_m: float,
	output_per_m: float,
	cache_write_mult: float = 1.25,
	cache_read_mult: float = 0.1,
) -> float:
	"""USD from API-reported tokens; cache multipliers default to Anthropic 5m ephemeral."""
	raw = (
		totals.input_tokens * input_per_m
		+ totals.cache_creation_input_tokens * input_per_m * cache_write_mult
		+ totals.cache_read_input_tokens * input_per_m * cache_read_mult
		+ totals.output_tokens * output_per_m
	)
	return raw / 1_000_000


def _int_field(usage: dict[str, Any], *keys: str) -> int:
	for key in keys:
		value = usage.get(key)
		if value is None:
			continue
		try:
			return int(value)
		except (TypeError, ValueError):
			continue
	return 0


def _hash_vec(text: str, dims: int) -> tuple[float, ...]:
	digest = hashlib.sha256(text.strip().lower().encode()).digest()
	vals: list[float] = []
	while len(vals) < dims:
		digest = hashlib.sha256(digest).digest()
		for i in range(0, len(digest) - 3, 4):
			raw = struct.unpack_from(">i", digest, i)[0]
			vals.append(raw / 2**31)
			if len(vals) >= dims:
				break
	norm = math.sqrt(sum(v * v for v in vals)) or 1.0
	return tuple(v / norm for v in vals)
