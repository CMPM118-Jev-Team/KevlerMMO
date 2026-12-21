"""Repo-local OpenCode plugin blocks unbounded foreground and background shells."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parents[2] / ".opencode" / "plugins" / "run-guard" / "guard.js"


def test_guard_rejects_background_unbounded_and_overlong_shell_calls():
	node = shutil.which("node")
	if node is None:
		pytest.skip("node is not installed")
	script = f"""
	import {{ assertShellAllowed }} from {json.dumps(GUARD.as_uri())};
	const cases = [
	  [{{command: "sleep 10", background: true}}, /background/],
	  [{{command: "sleep 10", timeout: 0}}, /timeout: 0/],
	  [{{command: "sleep 10", timeout: 600000}}, /exceeds/],
	  [{{command: "sleep 10 &"}}, /backgrounding/],
	];
	for (const [input, pattern] of cases) {{
	  let caught = null;
	  try {{ assertShellAllowed(input); }} catch (error) {{ caught = error; }}
	  if (!caught || !pattern.test(caught.message)) {{
	    throw new Error(`expected ${{pattern}} for ${{JSON.stringify(input)}}, got ${{caught}}`);
	  }}
	}}
	assertShellAllowed({{command: "echo hi", timeout: 1000}});
	assertShellAllowed({{command: "echo hi"}});
	console.log("ok");
	"""
	result = subprocess.run(
		[node, "--input-type=module", "-e", script],
		capture_output=True,
		text=True,
		timeout=10,
	)
	assert result.returncode == 0, result.stderr
	assert result.stdout.strip() == "ok"
