"""Plain, nmmo-free facts that prompts are built from.

A ``PromptContext`` is the seam between the harness and anything that enriches a
prompt (memories, personality, ...). It holds only JSON-ready data, so enrichers
never need an environment, a network client or a model.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PromptContext:
	"""Named facts extracted from one agent-tick, open to enrichment."""

	facts: dict[str, Any] = field(default_factory=dict)

	def merge(self, section: str, value: Any) -> None:
		"""Add or replace one named section."""
		self.facts[section] = value

	def get(self, section: str, default: Any = None) -> Any:
		"""Read one section, returning ``default`` when it is absent."""
		return self.facts.get(section, default)
