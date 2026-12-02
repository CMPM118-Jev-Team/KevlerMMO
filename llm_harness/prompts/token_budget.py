"""Cheap, dependency-free token estimate for prompt experiments."""

import json


def estimate_tokens(state: dict, questions: dict[str, dict]) -> int:
	"""Approximate the token count of one request from its JSON size."""
	text = json.dumps({"state": state, "questions": questions}, sort_keys=True)
	return len(text) // 4
