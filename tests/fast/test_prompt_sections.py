"""The canonical facts are the existing full state, wrapped for enrichment."""

from llm_harness_fixtures import make_snapshot

from llm_harness.perception import to_state
from llm_harness.prompts.context import PromptContext
from llm_harness.prompts.sections import facts_from_snapshot


def test_facts_are_the_existing_full_state():
	snapshot = make_snapshot()

	assert facts_from_snapshot(snapshot).facts == to_state(snapshot)


def test_facts_respect_entity_limit():
	snapshot = make_snapshot()

	assert len(facts_from_snapshot(snapshot, entity_limit=0).facts["entities"]) == 0


def test_context_merge_and_get():
	context = PromptContext()
	context.merge("memory", ["ate food"])

	assert context.get("memory") == ["ate food"]
	assert context.get("missing", "fallback") == "fallback"
