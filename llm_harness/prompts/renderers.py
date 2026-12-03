"""Ways of rendering a ``PromptContext`` into a System One ``state``."""

from typing import Protocol

from llm_harness.prompts.context import PromptContext


class StateRenderer(Protocol):
	"""Turn canonical facts into the ``state`` object sent with a request."""

	def render(self, context: PromptContext) -> dict:
		"""Render one context."""
		...


class JsonStateRenderer:
	"""Render the facts unchanged: the full JSON state the harness uses today."""

	def render(self, context: PromptContext) -> dict:
		"""Return a copy of the canonical facts as the request state."""
		return dict(context.facts)
