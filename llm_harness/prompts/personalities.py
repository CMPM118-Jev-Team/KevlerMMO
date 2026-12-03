"""Personality enrichers for the System One harness.

A ``Personality`` is data: a name plus two descriptions. The
``PersonalityEnricher`` injects it into a ``PromptContext`` in one of two
styles, so the two can be compared without changing the decision strategy or
the state renderer:

- ``instruction``: adds a ``"personality"`` section the model treats as rules.
- ``roleplay``: adds a ``"character"`` section the model treats as identity.

Each style carries its own description text written for that framing: the
instruction text tells the model how to act, while the roleplay text gives the
model a character to inhabit. The enricher does not rewrite the state or the
questions: it adds a named section, and the renderer or question builder decides
whether to use it.

Pure: no nmmo, model or network imports.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from llm_harness.perception import Snapshot
from llm_harness.prompts.context import PromptContext


class PersonalityStyle(Enum):
	"""Two ways to present a personality in a prompt."""

	instruction = "instruction"
	roleplay = "roleplay"


@dataclass(frozen=True)
class Personality:
	"""One personality: a stable name with instruction and roleplay descriptions."""

	name: str
	instruction: str
	roleplay: str


class Personalities:
	"""A named collection of ``Personality`` objects loaded from JSON.

	The JSON file maps a short label to an object with ``instruction`` and
	``roleplay`` string fields::

	    {"cautious": {"instruction": "...", "roleplay": "..."}, ...}
	"""

	def __init__(self, entries: dict[str, dict[str, str]]) -> None:
		self._entries: dict[str, Personality] = {
			label: Personality(label, spec["instruction"], spec["roleplay"])
			for label, spec in entries.items()
		}

	@classmethod
	def from_file(cls, path: str | Path) -> "Personalities":
		"""Load personalities from a JSON file."""
		import json

		text = Path(path).read_text(encoding="utf-8")
		return cls(json.loads(text))

	def get(self, name: str) -> Personality:
		"""Return the named personality, or raise ``KeyError``."""
		if name not in self._entries:
			raise KeyError(f"unknown personality {name!r}; known: {sorted(self._entries)}")
		return self._entries[name]

	@property
	def names(self) -> list[str]:
		"""All registered personality labels."""
		return sorted(self._entries)


def _instruction_block(personality: Personality) -> dict[str, Any]:
	"""Frame the personality as rules the model should follow."""
	return {
		"style": "instruction",
		"name": personality.name,
		"rules": personality.instruction,
	}


def _roleplay_block(personality: Personality) -> dict[str, Any]:
	"""Frame the personality as character identity the model inhabits."""
	return {
		"style": "roleplay",
		"name": personality.name,
		"character": personality.roleplay,
	}


@dataclass(frozen=True)
class PersonalityEnricher:
	"""Inject one personality into the context under a named section.

	The ``style`` controls the framing: ``instruction`` puts rules under
	``"personality"``, ``roleplay`` puts character under ``"character"``. Each
	style uses its own description text, so the instruction and roleplay framings
	present different prompts to the model.
	"""

	personality: Personality
	style: PersonalityStyle = PersonalityStyle.instruction

	def enrich(self, context: PromptContext, snapshot: Snapshot) -> None:
		"""Add the personality section to the context."""
		if self.style is PersonalityStyle.roleplay:
			context.merge("character", _roleplay_block(self.personality))
		else:
			context.merge("personality", _instruction_block(self.personality))


def make_enricher(
	personalities: Personalities,
	name: str,
	style: PersonalityStyle = PersonalityStyle.instruction,
) -> PersonalityEnricher:
	"""Build an enricher from a named personality collection."""
	return PersonalityEnricher(personalities.get(name), style)
