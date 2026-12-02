"""Optional on-disk debug log for observations, insight jobs, and tagged memory."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class MemoryDebugLog:
	"""Append-only JSONL logger under ``runs/memory-<stamp>/``.

	Args:
		root: Repository root (parent of ``runs/``).
		stamp: Folder suffix; default UTC timestamp.
	"""

	def __init__(self, root: Path, stamp: str | None = None) -> None:
		stamp = stamp or time.strftime("%Y%m%dT%H%M%S", time.gmtime())
		self.dir = Path(root) / "runs" / f"memory-{stamp}"
		self.dir.mkdir(parents=True, exist_ok=True)
		self.events_path = self.dir / "events.jsonl"
		self._fp = self.events_path.open("a", encoding="utf-8")
		meta = {"stamp": stamp, "events": str(self.events_path.name)}
		(self.dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

	@property
	def path(self) -> Path:
		"""Directory that holds this run's memory debug files."""
		return self.dir

	def close(self) -> None:
		"""Flush and close the events file."""
		self._fp.flush()
		self._fp.close()

	def write(self, kind: str, **payload: Any) -> None:
		"""Append one event. ``kind`` is e.g. observation, insight_job, tag, decision."""
		row = {"kind": kind, **payload}
		self._fp.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
		self._fp.flush()

	def log_observations(self, *, agent: str, tick: float, lines: list[str]) -> None:
		"""Log newly ingested observation sentences."""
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
		importances: list[float] | None = None,
	) -> None:
		"""Log one insight synthesis request/response (prompts included)."""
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
			importances=importances,
		)

	def log_tag(
		self,
		*,
		agent: str,
		tick: float,
		query: str,
		memory: dict | None,
	) -> None:
		"""Log the memory block attached to a decision state."""
		self.write("tag", agent=agent, tick=tick, query=query, memory=memory)

	def log_decision(self, *, agent: str, tick: Any, option_id: str, reward: float) -> None:
		"""Log a recorded action line used as insight context."""
		self.write("decision", agent=agent, tick=tick, option_id=option_id, reward=reward)
