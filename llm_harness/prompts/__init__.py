"""Composable prompt generation for the System One harness.

The ``full-json`` strategy reproduces the state and questions the harness has
always sent. Other strategies, and teammate-provided enrichers for memories or
personality, plug into the same interfaces without changing the policy.
"""

from llm_harness.prompts.context import PromptContext
from llm_harness.prompts.personalities import (
	Personalities,
	Personality,
	PersonalityEnricher,
	PersonalityStyle,
	make_enricher,
)
from llm_harness.prompts.questions import ActionQuestionBuilder, QuestionBuilder
from llm_harness.prompts.renderers import StateRenderer
from llm_harness.prompts.strategies import (
	ContextEnricher,
	PromptBundle,
	PromptStrategy,
	build,
	build_variants,
	get,
	register,
)

__all__ = [
	"ActionQuestionBuilder",
	"ContextEnricher",
	"Personalities",
	"Personality",
	"PersonalityEnricher",
	"PersonalityStyle",
	"PromptBundle",
	"PromptContext",
	"PromptStrategy",
	"QuestionBuilder",
	"StateRenderer",
	"build",
	"build_variants",
	"get",
	"make_enricher",
	"register",
]
