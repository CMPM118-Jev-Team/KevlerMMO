"""Send the map as an image instead of ASCII rows, and leave every other fact alone.

An enricher rather than a renderer: a renderer sees only the ``PromptContext``, and the
image is drawn from the snapshot's tiles and entities. Only ``map`` changes, so a run
with this strategy differs from ``full-json`` in the map's form and nothing else.
"""

from dataclasses import dataclass

from llm_harness.perception import MAP_RADIUS, Snapshot
from llm_harness.prompts.context import PromptContext
from llm_harness.vision import IMAGE_KEY, IMAGE_LEGEND, TILE_PX, render_map_image, to_data_uri


@dataclass(frozen=True)
class VisionMapEnricher:
	"""Replace ``map.rows`` with an attached image and its colour key."""

	tile_px: int = TILE_PX
	grid: bool = True

	def enrich(self, context: PromptContext, snapshot: Snapshot) -> None:
		"""Draw the view, put its data URI under ``IMAGE_KEY`` and point ``map`` at it."""
		png = render_map_image(snapshot, tile_px=self.tile_px, grid=self.grid)
		context.merge("map", {"radius": MAP_RADIUS, "image": "attached", "legend": IMAGE_LEGEND})
		context.merge(IMAGE_KEY, to_data_uri(png))
