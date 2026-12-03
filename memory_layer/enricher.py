"""Duck-typed ContextEnricher: recall insights into a prompt context.

Does not import ``llm_harness``. The harness calls ``enrich(context, snapshot)``
when building a System One request; ``context`` only needs ``facts`` and
``merge``, and ``snapshot`` is unused (facts already carry tick/vitals/task).
"""

from __future__ import annotations

from typing import Any

from memory_layer.pipeline import AgentMemory


class MemoryEnricher:
	"""Attach retrieved memory onto a prompt context for one agent."""

	def __init__(
		self,
		memory: AgentMemory,
		*,
		recall: int,
		decision_recall: int = 0,
	) -> None:
		self.memory = memory
		self.recall = recall
		self.decision_recall = decision_recall

	def enrich(self, context: Any, snapshot: Any = None) -> None:
		"""Merge a ``memory`` section when ``recall > 0``; no-op otherwise."""
		del snapshot  # facts already include tick / vitals / task
		if self.recall <= 0:
			return
		facts = context.facts
		you = facts.get("you") or {}
		task = facts.get("task") or {}
		query = (
			f"task {task.get('text')} hp={you.get('health')} "
			f"food={you.get('food')} water={you.get('water')}"
		)
		tagged = self.memory.enrich(
			dict(facts),
			recall=self.recall,
			decision_recall=self.decision_recall,
			query_text=query,
		)
		block = tagged.get("memory")
		if block is not None:
			context.merge("memory", block)
