"""Tests for MemoryDebugLog folder output."""

from memory_layer.debug_log import MemoryDebugLog


def test_memory_debug_log_writes_events(tmp_path):
	log = MemoryDebugLog(tmp_path, stamp="teststamp")
	assert log.dir.name == "memory-teststamp"
	log.log_observations(agent="agent-1", tick=1.0, lines=["food dropped"])
	log.log_insight_job(
		agent="agent-1",
		tick=1.0,
		system="sys",
		user="usr",
		raw="insight: stay fed",
		parsed=["stay fed"],
		source_ids=[1, 2],
		usage={"input_tokens": 3},
	)
	log.log_tag(agent="agent-1", tick=1.0, query="need food", memory={"lines": ["stay fed"]})
	log.close()
	events = (log.dir / "events.jsonl").read_text(encoding="utf-8").strip().splitlines()
	assert len(events) == 3
	assert '"kind": "observation"' in events[0]
	assert '"kind": "insight_job"' in events[1]
	assert "sys" in events[1]
