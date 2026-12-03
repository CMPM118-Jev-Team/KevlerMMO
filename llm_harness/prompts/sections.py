"""Extract the canonical facts for one agent-tick.

Pure: builds a ``PromptContext`` from a ``Snapshot`` by reusing
``perception.to_state``. The full JSON state stays the single source of truth, so
this refactor cannot change what a model sees.
"""

from llm_harness.perception import Snapshot, to_state
from llm_harness.prompts.context import PromptContext


def facts_from_snapshot(snapshot: Snapshot, *, entity_limit: int = 20) -> PromptContext:
	"""Wrap the existing full state as an enrichable context."""
	return PromptContext(dict(to_state(snapshot, entity_limit=entity_limit)))
