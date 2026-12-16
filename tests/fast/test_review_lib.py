"""Tests for the review-bot shell helpers in .github/scripts/review-lib.sh.

Exercises allowance_for_key, choose_best_key, and choose by sourcing the
shell library with a mock curl that returns fixture usage JSON per key.
Skips when jq or bash is not on PATH.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REVIEW_LIB = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "review-lib.sh"

pytestmark = pytest.mark.skipif(
	shutil.which("jq") is None or shutil.which("bash") is None,
	reason="requires jq and bash",
)


def _usage_json(remaining, status="active", s_limit=100, s_used=20):
	return {
		"budgets": [
			{"provider": "openrouter", "unit": "usd", "remaining": remaining, "status": status}
		],
		"meters": {"session": {"limit": s_limit, "used": s_used, "status": "active"}},
	}


def _setup_env(tmp_path, key_responses):
	"""Create mock curl on PATH, set RUNNER_TEMP, return env dict."""
	mock_dir = tmp_path / "mockbin"
	mock_dir.mkdir()
	for i, (_key, resp) in enumerate(key_responses.items()):
		(tmp_path / f"usage_{i}.json").write_text(json.dumps(resp))
	lines = [
		"#!/usr/bin/env bash",
		'key=""',
		'for arg in "$@"; do',
		'  case "$arg" in',
		'    "Authorization: Bearer "*) key="${arg#Authorization: Bearer }" ;;',
		"  esac",
		"done",
	]
	for i, key in enumerate(key_responses):
		fixture = tmp_path / f"usage_{i}.json"
		lines.append(f'[ "$key" = "{key}" ] && cat "{fixture}" && exit 0')
	default = {"budgets": [], "meters": {"session": {"limit": 0, "used": 0, "status": "active"}}}
	lines.append(f"cat <<JSON\n{json.dumps(default)}\nJSON")
	mock_curl = mock_dir / "curl"
	mock_curl.write_text("\n".join(lines) + "\n")
	mock_curl.chmod(0o755)
	runner_temp = tmp_path / "runner"
	runner_temp.mkdir()
	env = os.environ.copy()
	env["PATH"] = f"{mock_dir}:{env.get('PATH', '')}"
	env["RUNNER_TEMP"] = str(runner_temp)
	env["BAYLEAF_USAGE_URL"] = "http://mock/usage"
	return env


def _run_sh(env, script):
	return subprocess.run(
		["bash", "-c", f". '{REVIEW_LIB}'\n{script}"],
		env=env,
		capture_output=True,
		text=True,
	)


def test_allowance_for_key_returns_min_of_budget_and_session(tmp_path):
	key = "sk-bayleaf-grant-test1"
	env = _setup_env(tmp_path, {key: _usage_json(10, s_limit=100, s_used=20)})
	result = _run_sh(env, f'allowance_for_key "{key}"')
	assert result.returncode == 0
	assert int(result.stdout.strip()) == 10


def test_allowance_for_key_uses_session_when_lower(tmp_path):
	key = "sk-bayleaf-grant-test2"
	env = _setup_env(tmp_path, {key: _usage_json(50, s_limit=100, s_used=90)})
	result = _run_sh(env, f'allowance_for_key "{key}"')
	assert result.returncode == 0
	assert int(result.stdout.strip()) == 10


def test_choose_best_key_picks_highest_balance(tmp_path):
	key_lo = "sk-bayleaf-grant-lo"
	key_hi = "sk-bayleaf-grant-hi"
	env = _setup_env(tmp_path, {key_lo: _usage_json(5), key_hi: _usage_json(20)})
	env["BAYLEAF_API_KEY"] = key_lo
	env["BAYLEAF_API_KEY_1"] = key_hi
	result = _run_sh(env, 'choose_best_key; echo "NAME=$BEST_NAME ALLOW=$BEST_ALLOWANCE"')
	assert result.returncode == 0
	assert "NAME=BAYLEAF_API_KEY_1" in result.stdout
	assert "ALLOW=20" in result.stdout


def test_choose_best_key_treats_exhausted_as_zero(tmp_path):
	key_ex = "sk-bayleaf-grant-ex"
	key_act = "sk-bayleaf-grant-act"
	env = _setup_env(
		tmp_path,
		{key_ex: _usage_json(100, status="exhausted"), key_act: _usage_json(5)},
	)
	env["BAYLEAF_API_KEY"] = key_ex
	env["BAYLEAF_API_KEY_1"] = key_act
	result = _run_sh(env, 'choose_best_key; echo "NAME=$BEST_NAME ALLOW=$BEST_ALLOWANCE"')
	assert result.returncode == 0
	assert "NAME=BAYLEAF_API_KEY_1" in result.stdout
	assert "ALLOW=5" in result.stdout


def test_choose_best_key_fails_when_no_valid_keys(tmp_path):
	env = _setup_env(tmp_path, {})
	result = _run_sh(env, "choose_best_key")
	assert result.returncode != 0


def test_choose_returns_pro_when_above_threshold(tmp_path):
	key = "sk-bayleaf-grant-test"
	env = _setup_env(tmp_path, {key: _usage_json(50)})
	env["BAYLEAF_API_KEY"] = key
	env["PRO_MODELS"] = "pro"
	env["FLASH_MODELS"] = "flash"
	result = _run_sh(env, "choose 5")
	assert "pro flash" in result.stdout


def test_choose_returns_flash_when_below_threshold(tmp_path):
	key = "sk-bayleaf-grant-test"
	env = _setup_env(tmp_path, {key: _usage_json(2)})
	env["BAYLEAF_API_KEY"] = key
	env["PRO_MODELS"] = "pro"
	env["FLASH_MODELS"] = "flash"
	result = _run_sh(env, "choose 5")
	assert result.stdout.strip().splitlines()[-1] == "flash"


def test_redact_secrets_masks_credentials(tmp_path):
	env = _setup_env(tmp_path, {})
	secrets = [
		"sk-bayleaf-grant-abcdef0123456789",
		"ghp_" + "a" * 36,
		"github_pat_" + "b" * 40,
		"AKIA" + "C" * 16,
	]
	log = "\n".join(
		[f"token {s} leaked" for s in secrets]
		+ ["Authorization: Bearer abc.def-ghi123", "MY_API_KEY=hunter2hunter2", "plain line"]
	)
	result = subprocess.run(
		["bash", "-c", f". '{REVIEW_LIB}'\nredact_secrets"],
		env=env,
		input=log,
		capture_output=True,
		text=True,
	)
	assert result.returncode == 0
	for s in [*secrets, "abc.def-ghi123", "hunter2hunter2"]:
		assert s not in result.stdout
	assert "MY_API_KEY=[REDACTED]" in result.stdout
	assert "plain line" in result.stdout
