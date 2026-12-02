"""Tag retrieved insights onto a System One state dict."""

from __future__ import annotations

from collections.abc import Sequence

from memory_layer.store import MemoryStore


def tag_state(
	state: dict,
	store: MemoryStore,
	*,
	tick: float | None = None,
	recall: int = 5,
	query_embedding: Sequence[float] | None = None,
	decisions: Sequence[str] = (),
	decision_recall: int = 0,
) -> dict:
	"""Return a shallow copy of ``state`` with an optional ``memory`` block.

	Call after ``to_state`` (or any JSON-ready state dict) when memory is
	enabled. Does not mutate ``state``.

	Args:
		state: Existing System One state mapping.
		store: Per-agent store whose insights will be ranked.
		tick: Sim time for recency; defaults to ``state["tick"]`` when present.
		recall: How many insight lines to include. ``0`` omits ``memory`` entirely.
		query_embedding: Situation vector for cosine rank; ``None`` uses newest-first.
		decisions: Optional past choice strings for a ``decisions`` sub-list.
		decision_recall: Max decisions to append; ``0`` skips that field.

	Returns:
		New dict. Same keys as ``state``, plus ``memory`` when ``recall > 0``.
	"""
	if recall <= 0:
		return dict(state)

	sim_t = float(state.get("tick", 0) if tick is None else tick)
	picked = store.retrieve_insights(tick=sim_t, query_embedding=query_embedding, limit=recall)
	memory: dict = {
		"lines": [insight.text for insight in picked],
		"prompt": store.format_prompt(picked),
	}
	if decision_recall > 0 and decisions:
		memory["decisions"] = list(decisions)[-decision_recall:]

	out = dict(state)
	out["memory"] = memory
	return out
