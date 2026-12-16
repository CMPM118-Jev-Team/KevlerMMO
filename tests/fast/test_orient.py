"""The orient digest must stay cheap, read-only and correct on edge cases."""

import os

from scripts.orient import in_flight, newest, status_line


def test_in_flight_reads_only_that_section():
	text = (
		"# Notes\n\n## Traps\n- trap one\n\n"
		"## In flight\n- (2026-12-15) benchmark fixes\n- Kev plan\n\n## Later\n- no\n"
	)
	assert in_flight(text) == ["(2026-12-15) benchmark fixes", "Kev plan"]


def test_in_flight_joins_wrapped_bullets():
	text = "## In flight\n- (2026-12-15) first half\n  second half\n\n- next\n"
	assert in_flight(text) == ["(2026-12-15) first half second half", "next"]


def test_in_flight_is_empty_without_the_section():
	assert in_flight("# Notes\n\n## Traps\n- trap\n") == []


def test_status_line_uses_single_spacing():
	assert status_line(" M file.py") == " M file.py"
	assert status_line("?? docs/NOTES.md") == "?? docs/NOTES.md"


def test_newest_orders_by_mtime_and_skips_non_files(tmp_path):
	old = tmp_path / "old.jsonl"
	new = tmp_path / "new.jsonl"
	for path, mtime in ((old, 1_000_000), (new, 2_000_000)):
		path.write_text("x")
		os.utime(path, (mtime, mtime))
	(tmp_path / "directory").mkdir()

	found = newest([old, new, tmp_path / "missing", tmp_path / "directory"], 10)

	assert [path.name for path in found] == ["new.jsonl", "old.jsonl"]
	assert [path.name for path in newest([old, new], 1)] == ["new.jsonl"]
