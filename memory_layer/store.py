"""Dual store: raw observations + synthesized insights.

Port of SurvivalGame ``MemoryStream`` on origin/TheMemler (insight-bundle design).
Observations are a private event buffer; only ranked insights are meant for state.
"""

from __future__ import annotations

from collections.abc import Sequence

from memory_layer.config import MemoryConfig
from memory_layer.mathutil import cosine, minmax, norm_tags
from memory_layer.types import Insight, Observation, RankedInsight


class MemoryStore:
	"""Per-agent observation buffer and insight list.

	Typical flow: ``add_observation`` many times → when
	``pending_unreflected_count() >= config.bundle_size``, synthesize insights
	elsewhere → ``add_insight`` + ``mark_reflected`` → ``retrieve_insights`` /
	``tag_state`` for the model.
	"""

	def __init__(self, config: MemoryConfig | None = None) -> None:
		"""Create an empty store.

		Args:
			config: Caps and ranking knobs; defaults match SurvivalGame tip.
		"""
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

		Identical ``text`` (stripped) within ``config.merge_window`` sim-time
		increments ``count`` instead of inserting a new row.

		Args:
			text: Short event sentence from a feeder or test fixture.
			tick: Simulation time for merge window, ordering, and timestamps.
			tags: Optional tokens merged into the record's tag set.

		Returns:
			False when ``text`` is empty, or the buffer is at
			``observation_cap`` and eviction cannot make room.
		"""
		base = text.strip()
		if not base:
			return False
		window = self.config.merge_window
		for rec in self.observations:
			if rec.base == base and tick - rec.t <= window:
				rec.count += 1
				rec.text = f"{base} (x{rec.count})"
				rec.t = tick
				rec.last_access = tick
				rec.tags = norm_tags(tags, rec.text)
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
				tags=norm_tags(tags, base),
			)
		)
		self._next_obs_id += 1
		return True

	def pending_unreflected_count(self) -> int:
		"""How many observations are still waiting for an insight bundle."""
		return sum(1 for rec in self.observations if not rec.reflected)

	def unreflected_bundle(self, limit: int) -> list[Observation]:
		"""Return the oldest unreflected observations when at least ``limit`` wait.

		Args:
			limit: Bundle size (usually ``config.bundle_size``). ``<= 0`` → [].

		Returns:
			Exactly the first ``limit`` oldest pending rows, or ``[]`` if fewer
			than ``limit`` are unreflected (bundle not ready).
		"""
		if limit <= 0:
			return []
		pending = self._unreflected_sorted()
		if len(pending) < limit:
			return []
		return pending[:limit]

	def mark_reflected(self, obs_ids: Sequence[int]) -> None:
		"""Mark observations as covered by a finished insight job.

		Args:
			obs_ids: Observation ``id`` values from the bundle that was synthesized.
		"""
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
		"""Store a synthesized insight, or refresh a duplicate's ``last_access``.

		Duplicates are exact case-insensitive text or cosine >= ``dup_cosine``.
		Requires a non-empty ``embedding`` (SurvivalGame tip behavior).

		Args:
			text: Insight conclusion line (no observation index citations).
			tick: Sim time for ``t`` / ``last_access``.
			embedding: Relevance vector; empty rejects the insert.
			source_ids: Observation ids that produced this insight.
			importance: Frozen 0-9 Jev score; ``None`` uses ``default_importance``.

		Returns:
			True if stored or merged into an existing duplicate; False if
			``text`` or ``embedding`` is empty.
		"""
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
			if rec.embedding and cosine(rec.embedding, emb) >= dup:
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
		"""Return top insights for this situation and refresh their ``last_access``.

		Args:
			tick: Current sim time (recency and access stamp).
			query_embedding: Situation vector; ``None``/empty → newest-first.
			limit: Max insights; default ``config.top_k``.
		"""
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
		"""Rank insights without mutating access times.

		Score is ``minmax(recency) + minmax(cosine) * importance_01``.
		"""
		k = self.config.top_k if limit is None else max(0, int(limit))
		if not self.insights or k <= 0:
			return []
		query = tuple(float(x) for x in query_embedding) if query_embedding else ()
		if not query:
			return self.rank_insights_recent(limit=k)

		half = self.config.half_life
		recency = [0.5 ** (max(0.0, tick - rec.last_access) / half) for rec in self.insights]
		relevance = [cosine(rec.embedding, query) for rec in self.insights]
		nr = minmax(recency)
		nrel = minmax(relevance)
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

	def format_prompt(self, picked: Sequence[Insight]) -> str:
		"""Join insight texts for a ``Memory:`` line, or ``nothing yet`` if empty."""
		if not picked:
			return "nothing yet"
		return " | ".join(rec.text for rec in picked)

	def _unreflected_sorted(self) -> list[Observation]:
		"""Oldest-first unreflected observations."""
		pending = [rec for rec in self.observations if not rec.reflected]
		pending.sort(key=lambda rec: rec.t)
		return pending

	def _evict_observation(self) -> bool:
		"""Drop oldest reflected obs, or oldest any if none reflected yet."""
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
		"""Drop the least-recently-accessed insight to stay under cap."""
		if not self.insights:
			return
		worst = min(range(len(self.insights)), key=lambda i: self.insights[i].last_access)
		del self.insights[worst]
