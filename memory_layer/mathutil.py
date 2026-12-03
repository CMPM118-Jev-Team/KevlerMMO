"""Small vector/text helpers used by the memory store."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

_TOKEN = re.compile(r"[a-z0-9_]{2,}", re.I)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
	"""Return cosine similarity of two equal-length vectors, or 0.0 if empty/mismatch."""
	if not a or not b or len(a) != len(b):
		return 0.0
	dot = na = nb = 0.0
	for x, y in zip(a, b, strict=True):
		dot += x * y
		na += x * x
		nb += y * y
	if na <= 1e-7 or nb <= 1e-7:
		return 0.0
	return dot / (math.sqrt(na) * math.sqrt(nb))


def tokenize(text: str) -> list[str]:
	"""Split ``text`` into lowercase alphanumeric tokens of length >= 2."""
	return [m.group(0).lower() for m in _TOKEN.finditer(text)]


def norm_tags(tags: Sequence[str], text: str) -> tuple[str, ...]:
	"""Build a deduped tag tuple from explicit tags plus tokens in ``text``."""
	seen: dict[str, None] = {}
	for part in tags:
		for tok in tokenize(str(part)):
			seen[tok] = None
	for tok in tokenize(text):
		seen[tok] = None
	return tuple(seen)


def minmax(values: Sequence[float]) -> list[float]:
	"""Scale ``values`` to [0, 1] over the list; all zeros if span is tiny.

	Args:
		values: Non-empty sequence of floats (caller guarantees length >= 1).
	"""
	lo = hi = float(values[0])
	for v in values:
		lo = min(lo, float(v))
		hi = max(hi, float(v))
	span = hi - lo
	if span <= 1e-5:
		return [0.0 for _ in values]
	return [(float(v) - lo) / span for v in values]
