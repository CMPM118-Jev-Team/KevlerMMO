"""Cheap, dependency-free token estimate for prompt experiments."""

import json

from llm_harness.vision import IMAGE_KEY, IMAGE_TOKEN_ESTIMATE


def estimate_tokens(state: dict, questions: dict[str, dict]) -> int:
	"""Approximate the token count of one request from its JSON size.

	An attached image is priced as a fixed estimate, not by its base64 length, which
	would overcount it by about ten times.
	"""
	text_state = {key: value for key, value in state.items() if key != IMAGE_KEY}
	text = json.dumps({"state": text_state, "questions": questions}, sort_keys=True)
	return len(text) // 4 + (IMAGE_TOKEN_ESTIMATE if IMAGE_KEY in state else 0)
