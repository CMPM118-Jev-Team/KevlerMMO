"""Tests for decision_log_row default vs --log-jev shape."""

from llm_harness.decision_log import decision_log_row
from llm_harness.policy import Decision
from llm_harness.systemone import Response

BASE_KEYS = frozenset(
	{
		"tick",
		"agent",
		"source",
		"option",
		"plan",
		"trigger",
		"action",
		"confidence",
		"model",
		"input_tokens",
		"output_tokens",
		"latency_ms",
		"reward",
		"terminated",
		"error",
		"strategy",
		"decision_strategy",
		"token_estimate",
	}
)
JEV_KEYS = frozenset({"request_sent", "state", "questions", "answers"})


def _model_decision() -> Decision:
	return Decision(
		action={"Move": {"Direction": 1}},
		source="model",
		option_id="move:north",
		confidence=0.91,
		response=Response(
			model="jev-test",
			answers={
				"action": {"type": "choice", "choice": "move:north", "confidence": 0.91},
				"attack_target": {"type": "choice", "choice": "3", "confidence": 0.8},
			},
			input_tokens=10,
			output_tokens=2,
			latency_ms=12.5,
		),
		state={"you": {"health": 100}, "memory": {"lines": ["stay fed"]}},
		questions={"action": {"type": "choice", "criteria": {"move:north": "Go north"}}},
	)


def test_default_row_omits_jev_payload():
	row = decision_log_row(
		tick=3,
		agent_id=1,
		decision=_model_decision(),
		reward=0.25,
		terminated=False,
	)
	assert set(row) == BASE_KEYS
	assert row["confidence"] == 0.91
	assert row["model"] == "jev-test"
	assert "state" not in row
	assert "answers" not in row


def test_log_jev_includes_state_questions_and_answer_confidences():
	decision = _model_decision()
	row = decision_log_row(
		tick=3,
		agent_id=1,
		decision=decision,
		reward=0.25,
		terminated=False,
		log_jev=True,
	)
	assert set(row) == BASE_KEYS | JEV_KEYS
	assert row["request_sent"] is True
	assert row["state"] == decision.state
	assert row["questions"] == decision.questions
	assert row["answers"]["action"]["confidence"] == 0.91
	assert row["answers"]["attack_target"]["confidence"] == 0.8


def test_log_jev_rules_tick_does_not_imply_a_request():
	row = decision_log_row(
		tick=1,
		agent_id=2,
		decision=Decision(action={"Use": {"InventoryItem": 0}}, source="rules", option_id="use:0"),
		reward=0.0,
		terminated=False,
		log_jev=True,
	)
	assert row["request_sent"] is False
	assert row["state"] is None
	assert row["questions"] == {}
	assert row["answers"] == {}
