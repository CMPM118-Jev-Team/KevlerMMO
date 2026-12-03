"""Build insight chat prompts and parse ``insight:`` replies."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = REPO_ROOT / "prompts"

_CITE_RE = re.compile(r"\(because(?:\s+of)?\s+([^)]+)\)", re.I)
_NUMS_RE = re.compile(r"\(\s*\d+(?:\s*,\s*\d+)*\s*\)")

DEFAULT_QUESTION = (
	"You synthesize higher-level insights from the character context in the user "
	"message. Write 1 to 3 short insights. Reply with lines: insight: <conclusion>"
)


def load_prompt(name: str, default: str = "") -> str:
	"""Read a prompt file from ``prompts/``, or return ``default`` if missing."""
	path = PROMPTS / name
	if path.is_file():
		return path.read_text(encoding="utf-8").strip()
	return default


def insight_system_prompt(*, include_world_context: bool = True) -> str:
	"""Stable system text for insight chat (question + optional world rules)."""
	question = load_prompt("memory_insight_question.txt", DEFAULT_QUESTION)
	if not include_world_context:
		return question
	world = load_prompt("memory_insight_world_context.txt")
	if not world:
		return question
	return f"{question}\n\n{world}"


def insight_user_prompt(
	*,
	name: str = "agent",
	personality: str = "",
	observations: Sequence[str],
	prior_insights: Sequence[str] = (),
	recent_decisions: Sequence[str] = (),
) -> str:
	"""Variable user message: identity, priors, decisions, numbered observations."""
	parts = [
		f"Character: {name}",
		f"Personality: {personality.strip() or '(none)'}",
	]
	if prior_insights:
		parts.append("Prior insights:\n" + "\n".join(f"- {line}" for line in prior_insights))
	else:
		parts.append("Prior insights: (none yet)")
	if recent_decisions:
		parts.append("Recent choices:\n" + "\n".join(f"- {line}" for line in recent_decisions))
	numbered = [f"{i + 1}. {obs}" for i, obs in enumerate(observations)]
	parts.append("New observations:\n" + "\n".join(numbered))
	return "\n".join(parts)


def parse_insights(text: str) -> list[dict]:
	"""Parse insight lines; strip legacy observation-number citations.

	Returns:
		Up to 3 dicts with ``text`` and ``source_nums`` (usually empty after strip).
	"""
	out: list[dict] = []
	for raw in text.splitlines():
		line = raw.strip()
		if not line:
			continue
		lower = line.lower()
		if lower.startswith("insight:"):
			line = line[8:].strip()
		elif lower.startswith("- ") or (len(line) > 2 and line[0].isdigit() and line[1] in ".)"):
			line = line[2:].strip()
		source_nums: list[int] = []
		while True:
			match = _CITE_RE.search(line)
			if not match:
				break
			for part in match.group(1).split(","):
				part = part.strip()
				if part.isdigit():
					source_nums.append(int(part))
			line = (line[: match.start()] + line[match.end() :]).strip()
		citing = line.lower().find(" citing")
		if citing != -1:
			line = line[:citing].strip()
		while True:
			match = _NUMS_RE.search(line)
			if not match:
				break
			inside = match.group(0)[1:-1]
			for part in inside.split(","):
				part = part.strip()
				if part.isdigit():
					source_nums.append(int(part))
			line = (line[: match.start()] + line[match.end() :]).strip()
			line = re.sub(r"\s{2,}", " ", line).strip(" ,")
		if line:
			out.append({"text": line, "source_nums": source_nums})
		if len(out) >= 3:
			break
	return out
