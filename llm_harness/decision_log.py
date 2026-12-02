"""Build JSONL rows for System One decision logs."""

from __future__ import annotations

from llm_harness.policy import Decision


def decision_log_row(
	*,
	tick: int,
	agent_id: int,
	decision: Decision,
	reward: float,
	terminated: bool,
	log_jev: bool = False,
) -> dict:
	"""One JSONL row for the decision log.

	When ``log_jev`` is True, attach the exact state/questions sent to Jev and
	the full answers (including per-question confidence). Rules/idle/error ticks
	never called the model, so those fields stay empty and ``request_sent`` is
	False — we do not rebuild a payload Jev never saw.
	"""
	response = decision.response
	row = {
		"tick": tick,
		"agent": int(agent_id),
		"source": decision.source,
		"option": decision.option_id,
		"action": decision.action,
		"confidence": decision.confidence,
		"model": response.model if response else None,
		"input_tokens": response.input_tokens if response else 0,
		"output_tokens": response.output_tokens if response else 0,
		"latency_ms": round(response.latency_ms, 1) if response else None,
		"reward": round(float(reward), 4),
		"terminated": bool(terminated),
		"error": decision.error,
	}
	if log_jev:
		request_sent = response is not None
		row["request_sent"] = request_sent
		row["state"] = decision.state if request_sent else None
		row["questions"] = decision.questions if request_sent else {}
		row["answers"] = dict(response.answers) if response else {}
	return row
