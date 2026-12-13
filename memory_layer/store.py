"""Dual store: raw observations + synthesized insights."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9_]{2,}", re.I)


@dataclass(frozen=True)
class MemoryConfig:
	"""Tunable caps and recall counts for one ``MemoryStore``."""

	observation_cap: int = 80
	insight_cap: int = 40
	merge_window: float = 20.0
	half_life: float = 90.0
	bundle_size: int = 20
	top_k: int = 5
	dup_cosine: float = 0.92
	default_importance: float = 4.0
	importance_max: float = 9.0
	insight_context: int = 5
	decision_context: int = 5


@dataclass
class Observation:
	"""One short game-authored event sentence in the raw buffer."""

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
	"""One higher-level conclusion for recall."""

	id: int
	text: str
	t: float
	last_access: float
	embedding: tuple[float, ...]
	source_ids: tuple[int, ...]
	importance: float


@dataclass
class RankedInsight:
	"""One ranking row for inspectors; does not mutate the store."""

	index: int
	text: str
	t: float
	score: float
	recency: float
	relevance: float
	importance: float


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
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


def _minmax(values: Sequence[float]) -> list[float]:
	"""Scale ``values`` to [0, 1] over the list; all zeros if span is tiny."""
	lo = hi = float(values[0])
	for v in values:
		lo = min(lo, float(v))
		hi = max(hi, float(v))
	span = hi - lo
	if span <= 1e-5:
		return [0.0 for _ in values]
	return [(float(v) - lo) / span for v in values]


def _tokenize(text: str) -> list[str]:
	return [m.group(0).lower() for m in _TOKEN.finditer(text)]


def _norm_tags(tags: Sequence[str], text: str) -> tuple[str, ...]:
	seen: dict[str, None] = {}
	for part in tags:
		for tok in _tokenize(str(part)):
			seen[tok] = None
	for tok in _tokenize(text):
		seen[tok] = None
	return tuple(seen)


def _merge_tags(existing: Sequence[str], tags: Sequence[str], text: str) -> tuple[str, ...]:
	return _norm_tags(tuple(existing) + tuple(tags), text)


class MemoryStore:
	"""Per-agent observation buffer and insight list."""

	def __init__(self, config: MemoryConfig | None = None) -> None:
		self.config = config or MemoryConfig()
		self.observations: list[Observation] = []
		self.insights: list[Insight] = []
		self._next_obs_id = 1
		self._next_insight_id = 1

	def clear(self) -> None:
		"""Drop all observations and insights and reset id counters."""
		self.observations.clear()
		self.insights.clear()
		self._next_obs_id = 1
		self._next_insight_id = 1

	def add_observation(self, text: str, *, tick: float, tags: Sequence[str] = ()) -> bool:
		"""Add or merge a raw event sentence into the observation buffer.

		Already-reflected observations are never merged into. Tags are unioned
		with any existing record's tags.
		"""
		base = text.strip()
		if not base:
			return False
		window = self.config.merge_window
		for rec in self.observations:
			if rec.reflected:
				continue
			if rec.base == base and tick - rec.t <= window:
				rec.count += 1
				rec.text = f"{base} (x{rec.count})"
				rec.t = tick
				rec.last_access = tick
				rec.tags = _merge_tags(rec.tags, tags, rec.text)
				return True
		if len(self.observations) >= self.config.observation_cap and not self._evict_observation():
			return False
		self.observations.append(
			Observation(
				id=self._next_obs_id,
				base=base,
				text=base,
				count=1,
				t=float(tick),
				last_access=float(tick),
				reflected=False,
				tags=_norm_tags(tags, base),
			)
		)
		self._next_obs_id += 1
		return True

	def pending_unreflected_count(self) -> int:
		"""How many observations are still waiting for an insight bundle."""
		return sum(1 for rec in self.observations if not rec.reflected)

	def unreflected_bundle(self, limit: int) -> list[Observation]:
		"""Return the oldest unreflected observations when at least ``limit`` wait."""
		if limit <= 0:
			return []
		pending = self._unreflected_sorted()
		if len(pending) < limit:
			return []
		return pending[:limit]

	def recent_observations(self, limit: int) -> list[Observation]:
		"""Return the newest observations (any reflected state), newest last."""
		if limit <= 0:
			return []
		ordered = sorted(self.observations, key=lambda rec: rec.t)
		return ordered[-limit:]

	def mark_reflected(self, obs_ids: Sequence[int]) -> None:
		"""Mark observations as covered by a finished insight job."""
		want = {int(i) for i in obs_ids}
		for rec in self.observations:
			if rec.id in want:
				rec.reflected = True

	def add_insight(
		self,
		text: str,
		*,
		tick: float,
		embedding: Sequence[float],
		source_ids: Sequence[int] = (),
		importance: float | None = None,
	) -> bool:
		"""Store a synthesized insight, or refresh a duplicate's ``last_access``."""
		line = text.strip()
		emb = tuple(float(x) for x in embedding)
		if not line or not emb:
			return False
		norm = line.lower()
		for rec in self.insights:
			if rec.text.strip().lower() == norm:
				rec.last_access = float(tick)
				return True
		dup = self.config.dup_cosine
		for rec in self.insights:
			if rec.embedding and _cosine(rec.embedding, emb) >= dup:
				rec.last_access = float(tick)
				return True
		if len(self.insights) >= self.config.insight_cap:
			self._evict_insight()
		imp = self.config.default_importance if importance is None else float(importance)
		if imp < 0:
			imp = self.config.default_importance
		imp = max(0.0, min(self.config.importance_max, imp))
		self.insights.append(
			Insight(
				id=self._next_insight_id,
				text=line,
				t=float(tick),
				last_access=float(tick),
				embedding=emb,
				source_ids=tuple(int(i) for i in source_ids),
				importance=imp,
			)
		)
		self._next_insight_id += 1
		return True

	def importance_01(self, insight: Insight) -> float:
		"""Map frozen 0-9 importance onto [0, 1] for the ranking formula."""
		imp = insight.importance
		if imp < 0:
			imp = self.config.default_importance
		return max(0.0, min(1.0, imp / self.config.importance_max))

	def retrieve_insights(
		self,
		*,
		tick: float,
		query_embedding: Sequence[float] | None,
		limit: int | None = None,
	) -> list[Insight]:
		"""Return top insights for this situation and refresh their ``last_access``."""
		k = self.config.top_k if limit is None else max(0, int(limit))
		ranked = self.rank_insights(tick=tick, query_embedding=query_embedding, limit=k)
		out: list[Insight] = []
		for row in ranked:
			rec = self.insights[row.index]
			rec.last_access = float(tick)
			out.append(rec)
		return out

	def rank_insights(
		self,
		*,
		tick: float,
		query_embedding: Sequence[float] | None,
		limit: int | None = None,
	) -> list[RankedInsight]:
		"""Rank insights without mutating access times."""
		k = self.config.top_k if limit is None else max(0, int(limit))
		if not self.insights or k <= 0:
			return []
		query = tuple(float(x) for x in query_embedding) if query_embedding else ()
		if not query:
			return self.rank_insights_recent(limit=k)

		half = self.config.half_life
		recency = [0.5 ** (max(0.0, tick - rec.last_access) / half) for rec in self.insights]
		relevance = [_cosine(rec.embedding, query) for rec in self.insights]
		nr = _minmax(recency)
		nrel = _minmax(relevance)
		ranked = [
			RankedInsight(
				index=i,
				text=rec.text,
				t=rec.t,
				score=nr[i] + nrel[i] * self.importance_01(rec),
				recency=recency[i],
				relevance=relevance[i],
				importance=rec.importance,
			)
			for i, rec in enumerate(self.insights)
		]
		ranked.sort(key=lambda row: (-row.score, -self.insights[row.index].t))
		return ranked[: min(k, len(ranked))]

	def rank_insights_recent(self, limit: int | None = None) -> list[RankedInsight]:
		"""Newest-first ranking when no query embedding is available yet."""
		k = self.config.top_k if limit is None else max(0, int(limit))
		if not self.insights or k <= 0:
			return []
		ranked = [
			RankedInsight(
				index=i,
				text=rec.text,
				t=rec.t,
				score=rec.t,
				recency=1.0,
				relevance=-1.0,
				importance=rec.importance,
			)
			for i, rec in enumerate(self.insights)
		]
		ranked.sort(key=lambda row: -row.t)
		return ranked[: min(k, len(ranked))]

	def _unreflected_sorted(self) -> list[Observation]:
		pending = [rec for rec in self.observations if not rec.reflected]
		pending.sort(key=lambda rec: rec.t)
		return pending

	def _evict_observation(self) -> bool:
		any_reflected = any(rec.reflected for rec in self.observations)
		worst = -1
		worst_t = float("inf")
		for i, rec in enumerate(self.observations):
			if any_reflected and not rec.reflected:
				continue
			if rec.t < worst_t:
				worst = i
				worst_t = rec.t
		if worst < 0:
			return False
		del self.observations[worst]
		return True

	def _evict_insight(self) -> None:
		if not self.insights:
			return
		worst = min(range(len(self.insights)), key=lambda i: self.insights[i].last_access)
		del self.insights[worst]
