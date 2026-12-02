"""Glue: feed observations, optionally synthesize insights, tag state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from memory_layer.backend import ChatBackend
from memory_layer.config import MemoryConfig
from memory_layer.embed import Embedder, FakeEmbedder
from memory_layer.feeder import observations_from_states
from memory_layer.importance import apply_importance_scores, build_importance_questions
from memory_layer.store import MemoryStore
from memory_layer.synthesize import (
	insight_system_prompt,
	insight_user_prompt,
	parse_insights,
)
from memory_layer.tag import tag_state
from memory_layer.usage import UsageTotals, add_usage


@dataclass
class AgentMemory:
	"""Per-agent memory runtime used by play scripts."""

	store: MemoryStore = field(default_factory=MemoryStore)
	decisions: list[str] = field(default_factory=list)
	previous_state: dict[str, Any] | None = None
	name: str = "agent"
	config: MemoryConfig = field(default_factory=MemoryConfig)
	embedder: Embedder = field(default_factory=FakeEmbedder)
	chat: ChatBackend | None = None
	score_importance: bool = False
	system_one_client: Any = None
	debug_log: Any = None
	chat_usage: UsageTotals = field(default_factory=UsageTotals)

	def ingest_state(self, state: dict[str, Any]) -> list[str]:
		"""Diff against the previous state and append observations.

		Returns:
			Observation lines that were added this call.
		"""
		tick = float(state.get("tick", 0))
		lines = observations_from_states(self.previous_state, state)
		for line in lines:
			self.store.add_observation(line, tick=tick, tags=("nmmo",))
		if self.debug_log is not None:
			self.debug_log.log_observations(agent=self.name, tick=tick, lines=lines)
		self.previous_state = state
		return lines

	def maybe_synthesize(self) -> list[str]:
		"""If a full bundle is ready and chat is configured, create insights."""
		bundle = self.store.unreflected_bundle(self.config.bundle_size)
		if not bundle or self.chat is None:
			return []
		obs_texts = [rec.text for rec in bundle]
		source_ids = [rec.id for rec in bundle]
		prior = [ins.text for ins in self.store.insights[-self.config.insight_context :]]
		system = insight_system_prompt()
		user = insight_user_prompt(
			name=self.name,
			observations=obs_texts,
			prior_insights=prior,
			recent_decisions=self.decisions[-self.config.decision_context :],
		)
		result = self.chat.complete(system=system, user=user)
		add_usage(self.chat_usage, result.usage)
		parsed = parse_insights(result.text)
		texts = [row["text"] for row in parsed]
		if not texts:
			if self.debug_log is not None:
				self.debug_log.log_insight_job(
					agent=self.name,
					tick=float(bundle[-1].t),
					system=system,
					user=user,
					raw=result.text,
					parsed=[],
					source_ids=source_ids,
					usage=result.usage,
				)
			return []
		importances = [self.config.default_importance] * len(texts)
		if self.score_importance and self.system_one_client is not None:
			questions = build_importance_questions(texts, name=self.name)
			# frozen state snapshot for scoring
			frozen = tag_state(
				self.previous_state or {"tick": bundle[-1].t},
				self.store,
				recall=min(5, self.config.top_k),
			)
			response = self.system_one_client.system_one(frozen, questions)
			importances = apply_importance_scores(response.answers, len(texts))
		vectors = self.embedder.embed(texts)
		tick = float(bundle[-1].t)
		for text_line, emb, imp in zip(texts, vectors, importances, strict=True):
			self.store.add_insight(
				text_line, tick=tick, embedding=emb, source_ids=source_ids, importance=imp
			)
		self.store.mark_reflected(source_ids)
		if self.debug_log is not None:
			self.debug_log.log_insight_job(
				agent=self.name,
				tick=tick,
				system=system,
				user=user,
				raw=result.text,
				parsed=texts,
				source_ids=source_ids,
				usage=result.usage,
				importances=importances,
			)
		return texts

	def enrich(
		self,
		state: dict[str, Any],
		*,
		recall: int,
		decision_recall: int = 0,
		query_text: str = "",
	) -> dict[str, Any]:
		"""Tag retrieved insights onto ``state`` for the model request."""
		query_embedding = None
		if query_text:
			query_embedding = self.embedder.embed([query_text])[0]
		out = tag_state(
			state,
			self.store,
			recall=recall,
			query_embedding=query_embedding,
			decisions=self.decisions,
			decision_recall=decision_recall,
		)
		if self.debug_log is not None:
			self.debug_log.log_tag(
				agent=self.name,
				tick=float(state.get("tick", 0)),
				query=query_text,
				memory=out.get("memory"),
			)
		return out

	def record_decision(self, option_id: str | None, reward: float = 0.0) -> None:
		"""Append a short decision line for later insight context / decision_recall."""
		if not option_id:
			return
		tick = (self.previous_state or {}).get("tick", "?")
		self.decisions.append(f"tick {tick}: {option_id} -> {reward:+.2f}")
		if self.debug_log is not None:
			self.debug_log.log_decision(
				agent=self.name, tick=tick, option_id=option_id, reward=reward
			)
