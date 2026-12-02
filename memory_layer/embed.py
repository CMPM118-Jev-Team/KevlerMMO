"""Embedding helpers, including a deterministic fake embedder for tests."""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
	"""Produces one embedding vector per input string."""

	def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
		"""Return one vector per input string."""


class FakeEmbedder:
	"""Hash-based unit vectors so ranking tests need no network.

	Args:
		dims: Embedding length (at least 8).
	"""

	def __init__(self, dims: int = 32) -> None:
		self.dims = max(8, int(dims))

	def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
		"""Embed each string into a deterministic unit vector."""
		return [_hash_vec(text, self.dims) for text in texts]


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
