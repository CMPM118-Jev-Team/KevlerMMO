"""Swappable decision strategies: what the model decides and how it acts.

``plan`` reproduces the current multi-tick behavior. ``direct`` gives the model
per-tick control for distillation. Prompt strategies own the wording of the
questions, so either strategy can be paired with any prompt strategy that
supports its question kind.
"""

from llm_harness.decisions.base import (
	DAMAGE_COOLDOWN,
	INTERVAL,
	Decision,
	DecisionRequest,
	DecisionStrategy,
	get,
	preview_request,
	register,
)
from llm_harness.decisions.direct import DirectStrategy
from llm_harness.decisions.plan import PlanStrategy

register(PlanStrategy())
register(DirectStrategy())

__all__ = [
	"DAMAGE_COOLDOWN",
	"INTERVAL",
	"Decision",
	"DecisionRequest",
	"DecisionStrategy",
	"DirectStrategy",
	"PlanStrategy",
	"get",
	"preview_request",
	"register",
]
