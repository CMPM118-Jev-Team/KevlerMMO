"""Knobs for the memory layer (mirrors SurvivalGame tip defaults)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryConfig:
	"""Tunable caps and recall counts for one ``MemoryStore``.

	Attributes:
		observation_cap: Max raw event sentences kept per agent.
		insight_cap: Max synthesized insights kept per agent.
		merge_window: Sim-time window where identical text increments a count.
		half_life: Sim-time for recency to halve after an insight was last shown.
		bundle_size: Unreflected observations required before an insight job.
		top_k: Default how many insights retrieval returns.
		dup_cosine: Cosine threshold to treat a new insight as a duplicate.
		default_importance: Jev mid score (0-9) used when scoring is off or fails.
		importance_max: Top of the importance scale (System One allows 10 levels).
		insight_context: How many prior insights to feed the synthesizer.
		decision_context: How many recent choices to feed the synthesizer.
	"""

	observation_cap: int = 80
	insight_cap: int = 40
	merge_window: float = 20.0
	half_life: float = 90.0
	bundle_size: int = 20
	top_k: int = 5
	dup_cosine: float = 0.92
	default_importance: float = 4.0
	importance_max: float = 9.0
	insight_context: int = 5
	decision_context: int = 5
