"""Build JSONL rows for System One decision logs."""

from __future__ import annotations

from llm_harness.decisions import Decision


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
	the full answers (including per-question confidence). Follow/idle/error ticks
	that never called the model leave those fields empty and ``request_sent`` is
	False — we do not rebuild a payload Jev never saw.
	"""
	response = decision.response
	bundle = decision.bundle
	row = {
		"tick": tick,
		"agent": int(agent_id),
		"source": decision.source,
		"option": decision.option_id,
		"plan": decision.plan_id,
		"trigger": decision.trigger,
		"action": decision.action,
		"confidence": decision.confidence,
		"model": response.model if response else None,
		"input_tokens": response.input_tokens if response else 0,
		"output_tokens": response.output_tokens if response else 0,
		"latency_ms": round(response.latency_ms, 1) if response else None,
		"reward": round(float(reward), 4),
		"terminated": bool(terminated),
		"error": decision.error,
		"strategy": bundle.name if bundle else None,
		"decision_strategy": decision.decision_strategy,
		"token_estimate": bundle.token_estimate if bundle else None,
	}
	if log_jev:
		request_sent = response is not None
		row["request_sent"] = request_sent
		row["state"] = decision.state if request_sent else None
		row["questions"] = decision.questions if request_sent else {}
		row["answers"] = dict(response.answers) if response else {}
	return row
