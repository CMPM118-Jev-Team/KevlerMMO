"""Dataclasses for the dual observation / insight store."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Observation:
	"""One short game-authored event sentence in the raw buffer.

	Attributes:
		id: Monotonic id used by ``mark_reflected`` and insight ``source_ids``.
		base: Unmerged text (merge key); ``text`` may add ``(xN)``.
		text: Display form, possibly with a repeat count.
		count: How many times this base merged inside the merge window.
		t: Sim time when last written or merged.
		last_access: Sim time last touched (merge refreshes this).
		reflected: True after an insight job covered this observation.
		tags: Token set from caller tags plus tokens from the text.
	"""

	id: int
	base: str
	text: str
	count: int
	t: float
	last_access: float
	reflected: bool
	tags: tuple[str, ...]


@dataclass
class Insight:
	"""One higher-level conclusion shown in ``Memory:`` / ``state["memory"]``.

	Attributes:
		id: Monotonic insight id.
		text: The conclusion line (no observation index citations).
		t: Sim time when stored.
		last_access: Refreshed when retrieval shows this insight.
		embedding: Vector used for cosine relevance; required at insert.
		source_ids: Observation ids from the bundle that produced this insight.
		importance: Frozen 0-9 score from Jev (or default mid when unscored).
	"""

	id: int
	text: str
	t: float
	last_access: float
	embedding: tuple[float, ...]
	source_ids: tuple[int, ...]
	importance: float


@dataclass
class RankedInsight:
	"""One ranking row for inspectors; does not mutate the store.

	Attributes:
		index: Index into ``MemoryStore.insights``.
		text: Insight text at rank time.
		t: Creation sim time (tie-break).
		score: Combined retrieval score.
		recency: Raw half-life recency before min-max.
		relevance: Cosine to the query (-1 when newest-first fallback).
		importance: Frozen 0-9 importance.
	"""

	index: int
	text: str
	t: float
	score: float
	recency: float
	relevance: float
	importance: float
