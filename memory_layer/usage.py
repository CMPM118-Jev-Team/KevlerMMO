"""Accumulate insight-chat token usage and estimate USD cost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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
