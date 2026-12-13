"""AgentMemory orchestration and duck-typed MemoryEnricher."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from memory_layer.events import observations_from_snapshot
from memory_layer.protocols import (
	ChatClient,
	ChatResult,
	Embedder,
	FakeEmbedder,
	UsageTotals,
	add_usage,
)
from memory_layer.store import MemoryConfig, MemoryStore
from memory_layer.synthesize import (
	insight_system_prompt,
	insight_user_prompt,
	parse_insights,
)


class MemoryDebugLog:
	"""Append-only JSONL logger under ``runs/memory-<stamp>/`` (thread-safe)."""

	def __init__(self, root: Path, stamp: str | None = None) -> None:
		stamp = stamp or time.strftime("%Y%m%dT%H%M%S", time.gmtime())
		self.dir = Path(root) / "runs" / f"memory-{stamp}"
		self.dir.mkdir(parents=True, exist_ok=True)
		self.events_path = self.dir / "events.jsonl"
		self._fp = self.events_path.open("a", encoding="utf-8")
		self._lock = threading.Lock()
		self._closed = False
		meta = {"stamp": stamp, "events": str(self.events_path.name)}
		(self.dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

	@property
	def path(self) -> Path:
		return self.dir

	def close(self) -> None:
		with self._lock:
			if self._closed:
				return
			self._closed = True
			self._fp.flush()
			self._fp.close()

	def write(self, kind: str, **payload: Any) -> None:
		row = {"kind": kind, **payload}
		with self._lock:
			if self._closed:
				return
			self._fp.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
			self._fp.flush()

	def log_observations(self, *, agent: str, tick: float, lines: list[str]) -> None:
		if not lines:
			return
		self.write("observation", agent=agent, tick=tick, lines=lines)

	def log_insight_job(
		self,
		*,
		agent: str,
		tick: float,
		system: str,
		user: str,
		raw: str,
		parsed: list[str],
		source_ids: list[int],
		usage: dict | None = None,
	) -> None:
		self.write(
			"insight_job",
			agent=agent,
			tick=tick,
			system=system,
			user=user,
			raw=raw,
			parsed=parsed,
			source_ids=source_ids,
			usage=usage or {},
		)

	def log_tag(self, *, agent: str, tick: float, query: str, memory: dict | None) -> None:
		self.write("tag", agent=agent, tick=tick, query=query, memory=memory)

	def log_decision(self, *, agent: str, tick: Any, option_id: str, reward: float) -> None:
		self.write("decision", agent=agent, tick=tick, option_id=option_id, reward=reward)


@dataclass
class AgentMemory:
	"""Per-agent memory runtime used by play scripts and System 2 seams."""

	store: MemoryStore = field(default_factory=MemoryStore)
	decisions: list[str] = field(default_factory=list)
	guidance: list[tuple[float, str]] = field(default_factory=list)
	previous_snapshot: Any | None = None
	name: str = "agent"
	config: MemoryConfig = field(default_factory=MemoryConfig)
	embedder: Embedder = field(default_factory=FakeEmbedder)
	chat: ChatClient | None = None
	debug_log: MemoryDebugLog | None = None
	chat_usage: UsageTotals = field(default_factory=UsageTotals)
	prompts_dir: Path | None = None
	_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
	_in_flight: set[int] = field(default_factory=set, repr=False)
	_synth_thread: threading.Thread | None = field(default=None, repr=False, init=False)

	def __post_init__(self) -> None:
		# Ensure store knobs match AgentMemory.config (default_factory ignores config=).
		if self.store.config is not self.config:
			self.store = MemoryStore(self.config)

	def ingest_snapshot(self, snapshot: Any) -> list[str]:
		"""Diff against the previous snapshot and append observations."""
		tick = float(
			getattr(snapshot, "tick", 0)
			if not isinstance(snapshot, dict)
			else snapshot.get("tick", 0)
		)
		with self._lock:
			lines = observations_from_snapshot(self.previous_snapshot, snapshot)
			for line in lines:
				self.store.add_observation(line, tick=tick, tags=("nmmo",))
			self.previous_snapshot = snapshot
		if self.debug_log is not None:
			self.debug_log.log_observations(agent=self.name, tick=tick, lines=lines)
		return lines

	# Back-compat alias used by older call sites / tests.
	def ingest_state(self, state: dict[str, Any]) -> list[str]:
		return self.ingest_snapshot(state)

	def maybe_synthesize(self) -> None:
		"""If a full bundle is ready, synthesize insights on a background thread."""
		if self.chat is None:
			return
		with self._lock:
			if self._synth_thread is not None and self._synth_thread.is_alive():
				return
			bundle = self.store.unreflected_bundle(self.config.bundle_size)
			if not bundle:
				return
			source_ids = [rec.id for rec in bundle]
			if any(i in self._in_flight for i in source_ids):
				return
			self._in_flight.update(source_ids)
			obs_texts = [rec.text for rec in bundle]
			tick = float(bundle[-1].t)
			prior = [ins.text for ins in self.store.insights[-self.config.insight_context :]]
			decisions = list(self.decisions[-self.config.decision_context :])
			guidance = [text for _t, text in self.guidance[-3:]]
			thread = threading.Thread(
				target=self._run_synthesis,
				args=(obs_texts, source_ids, prior, decisions, guidance, tick),
				daemon=True,
				name=f"memory-synth-{self.name}",
			)
			self._synth_thread = thread
			thread.start()

	def flush(self, timeout: float = 60.0) -> bool:
		"""Wait for any in-flight synthesis to finish (tests / episode end).

		Returns:
			True if no synth thread is alive afterward.
		"""
		thread = self._synth_thread
		if thread is not None:
			thread.join(timeout=timeout)
			return not thread.is_alive()
		return True

	def _run_synthesis(
		self,
		obs_texts: list[str],
		source_ids: list[int],
		prior: list[str],
		decisions: list[str],
		guidance: list[str],
		tick: float,
	) -> None:
		system = insight_system_prompt(prompts_dir=self.prompts_dir)
		user = insight_user_prompt(
			name=self.name,
			observations=obs_texts,
			prior_insights=prior,
			recent_decisions=decisions,
			guidance=guidance,
			current_tick=tick,
		)
		raw = ""
		usage: dict = {}
		parsed_texts: list[str] = []
		try:
			assert self.chat is not None
			result: ChatResult = self.chat.complete(system=system, user=user)
			raw = result.text
			usage = dict(result.usage or {})
			parsed_texts = [row["text"] for row in parse_insights(result.text)]
			vectors: list[tuple[float, ...]] = []
			if parsed_texts:
				try:
					vectors = self.embedder.embed(parsed_texts)
				except Exception:
					dims = self._fallback_embed_dims()
					vectors = FakeEmbedder(dims=dims).embed(parsed_texts)
			with self._lock:
				add_usage(self.chat_usage, usage)
				for text_line, emb in zip(parsed_texts, vectors, strict=True):
					self.store.add_insight(
						text_line,
						tick=tick,
						embedding=emb,
						source_ids=source_ids,
					)
				# Always mark reflected — empty/malformed parse must not retry forever.
				self.store.mark_reflected(source_ids)
				self._in_flight.difference_update(source_ids)
		except Exception as exc:
			print(  # noqa: T201
				f"memory synth failed for {self.name}: {type(exc).__name__}: {exc}",
				file=sys.stderr,
			)
			with self._lock:
				# Fail open: mark reflected so we don't burn API on the same bundle.
				self.store.mark_reflected(source_ids)
				self._in_flight.difference_update(source_ids)
		if self.debug_log is not None:
			self.debug_log.log_insight_job(
				agent=self.name,
				tick=tick,
				system=system,
				user=user,
				raw=raw,
				parsed=parsed_texts,
				source_ids=source_ids,
				usage=usage,
			)

	def _fallback_embed_dims(self) -> int:
		"""Prefer existing insight dims so FakeEmbedder fallback still ranks."""
		with self._lock:
			if self.store.insights and self.store.insights[0].embedding:
				return max(8, len(self.store.insights[0].embedding))
		return 32

	def record_guidance(self, text: str, tick: float) -> None:
		"""Record System 2 / planner guidance for later insight synthesis."""
		line = text.strip()
		if not line:
			return
		with self._lock:
			self.guidance.append((float(tick), line))
			if len(self.guidance) > 20:
				self.guidance = self.guidance[-20:]

	def planner_context(self, *, insight_limit: int = 5, observation_limit: int = 10) -> dict:
		"""Shared read API: top insights + recent unreflected observations."""
		with self._lock:
			tick = 0.0
			if self.previous_snapshot is not None:
				if isinstance(self.previous_snapshot, dict):
					tick = float(self.previous_snapshot.get("tick", 0))
				else:
					tick = float(getattr(self.previous_snapshot, "tick", 0))
			insights = self.store.retrieve_insights(
				tick=tick, query_embedding=None, limit=insight_limit
			)
			recent = self.store.recent_observations(observation_limit)
			unreflected = [rec for rec in recent if not rec.reflected]
			return {
				"insights": [ins.text for ins in insights],
				"recent_observations": [rec.text for rec in unreflected],
			}

	def recall_lines(
		self,
		*,
		tick: float,
		recall: int,
		query_text: str = "",
	) -> list[str]:
		"""Ranked insight lines for enrichers; fail open to newest-first / empty."""
		if recall <= 0:
			return []
		try:
			query_embedding = None
			if query_text:
				query_embedding = self.embedder.embed([query_text])[0]
			with self._lock:
				picked = self.store.retrieve_insights(
					tick=tick, query_embedding=query_embedding, limit=recall
				)
			return [insight.text for insight in picked]
		except Exception:
			with self._lock:
				ranked = self.store.rank_insights_recent(limit=recall)
				return [row.text for row in ranked]

	def record_decision(self, option_id: str | None, reward: float = 0.0) -> None:
		"""Append a short decision line for later insight context."""
		if not option_id:
			return
		with self._lock:
			snap = self.previous_snapshot
			if isinstance(snap, dict):
				tick = snap.get("tick", "?")
			elif snap is not None:
				tick = getattr(snap, "tick", "?")
			else:
				tick = "?"
			self.decisions.append(f"tick {tick}: {option_id} -> {reward:+.2f}")
			keep = max(self.config.decision_context * 4, 40)
			if len(self.decisions) > keep:
				self.decisions = self.decisions[-keep:]
		if self.debug_log is not None:
			self.debug_log.log_decision(
				agent=self.name, tick=tick, option_id=option_id, reward=reward
			)


class MemoryEnricher:
	"""Duck-typed ContextEnricher: recall insights into a prompt context.

	Does not import ``llm_harness``. Reads tick/vitals/task from ``snapshot``
	first, falling back to ``context.facts``. Omits ``memory`` when empty.
	"""

	def __init__(
		self,
		memory: AgentMemory,
		*,
		recall: int,
		max_lines: int | None = None,
		max_chars: int = 800,
	) -> None:
		self.memory = memory
		self.recall = recall
		self.max_lines = recall if max_lines is None else max_lines
		self.max_chars = max_chars

	def enrich(self, context: Any, snapshot: Any = None) -> None:
		"""Merge a budgeted ``memory`` section, or omit it when empty."""
		if self.recall <= 0:
			return
		tick, query = _query_from_snapshot_or_facts(snapshot, context)
		lines = self.memory.recall_lines(tick=tick, recall=self.recall, query_text=query)
		lines = _budget_lines(lines, max_lines=self.max_lines, max_chars=self.max_chars)
		if not lines:
			return
		block = {"lines": lines}
		context.merge("memory", block)
		if self.memory.debug_log is not None:
			self.memory.debug_log.log_tag(
				agent=self.memory.name, tick=tick, query=query, memory=block
			)


def _query_from_snapshot_or_facts(snapshot: Any, context: Any) -> tuple[float, str]:
	facts = getattr(context, "facts", None) or {}
	tick = 0.0
	task_text = ""
	health = food = water = None
	if snapshot is not None and not isinstance(snapshot, dict):
		tick = float(getattr(snapshot, "tick", 0) or 0)
		task_text = str(getattr(snapshot, "task_text", "") or "")
		health = getattr(snapshot, "health", None)
		food = getattr(snapshot, "food", None)
		water = getattr(snapshot, "water", None)
	elif isinstance(snapshot, dict):
		tick = float(snapshot.get("tick", 0) or 0)
		task = snapshot.get("task") or {}
		you = snapshot.get("you") or {}
		task_text = str(task.get("text") or "")
		health, food, water = you.get("health"), you.get("food"), you.get("water")
	if not task_text and isinstance(facts, dict):
		tick = float(facts.get("tick", tick) or tick)
		task = facts.get("task") or {}
		you = facts.get("you") or {}
		task_text = str(task.get("text") or "")
		health = health if health is not None else you.get("health")
		food = food if food is not None else you.get("food")
		water = water if water is not None else you.get("water")
	query = f"task {task_text} hp={health} food={food} water={water}"
	return tick, query


def _budget_lines(lines: Sequence[str], *, max_lines: int, max_chars: int) -> list[str]:
	out: list[str] = []
	used = 0
	for line in lines:
		if len(out) >= max_lines:
			break
		text = line.strip()
		if not text:
			continue
		# +1 for newline join cost when packing.
		extra = len(text) + (1 if out else 0)
		if used + extra > max_chars:
			remain = max_chars - used - (1 if out else 0)
			if remain >= 16:
				out.append(text[:remain].rstrip() + "…")
			break
		out.append(text)
		used += extra
	return out
