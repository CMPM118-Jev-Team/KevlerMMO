"""Deterministic offline stand-in for the System One client."""

import hashlib
import json
import random

from llm_harness.systemone import Response


class FakeClient:
	"""Deterministic stand-in for ``--dry-run``: a random legal criterion per question.

	Each answer is drawn from its own RNG seeded by the question's content, so
	the sequence is independent of thread scheduling and of how many questions
	earlier calls happened to ask.
	"""

	def __init__(self, seed: int = 0) -> None:
		self.seed = seed

	def system_one(self, state: dict, questions: dict[str, dict]) -> Response:
		answers = {}
		for name, question in questions.items():
			criteria = sorted(question.get("criteria") or {})
			if question.get("type") == "choice" and criteria:
				digest = hashlib.sha256(
					json.dumps(
						{"seed": self.seed, "name": name, "question": question}, sort_keys=True
					).encode()
				).hexdigest()
				rng = random.Random(digest)
				answers[name] = {
					"type": "choice",
					"choice": rng.choice(criteria),
					"confidence": 1.0,
				}
		return Response(model="fake", answers=answers)
