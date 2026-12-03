#!/usr/bin/env python3
# ruff: noqa: E402
"""Dry-run or live insight synthesis against fixture bundles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from memory_layer.backend import ChatBackend
from memory_layer.synthesize import (
	insight_system_prompt,
	insight_user_prompt,
	parse_insights,
)


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--bundles",
		default=str(REPO_ROOT / "tests/fast/fixtures/insight_bundles.json"),
	)
	parser.add_argument("--adapter", choices=["openai", "anthropic"], default="anthropic")
	parser.add_argument("--dry-run", action="store_true")
	parser.add_argument("--model", default="")
	parser.add_argument("--limit", type=int, default=1, help="how many bundles to run")
	args = parser.parse_args()

	bundles = json.loads(Path(args.bundles).read_text(encoding="utf-8"))
	system = insight_system_prompt()
	chat = None if args.dry_run else ChatBackend(adapter=args.adapter, model=args.model)

	for i, bundle in enumerate(bundles[: args.limit]):
		obs = bundle.get("observations") or bundle.get("obs") or []
		name = str(bundle.get("name", f"agent-{i}"))
		user = insight_user_prompt(
			name=name,
			personality=str(bundle.get("personality", "")),
			observations=obs,
			prior_insights=bundle.get("prior_insights") or [],
			recent_decisions=bundle.get("recent_decisions") or [],
		)
		print(f"=== bundle {i} ({name}) ===")
		if args.dry_run:
			print(system[:400], "...\n")
			print(user)
			continue
		assert chat is not None
		result = chat.complete(system=system, user=user)
		parsed = parse_insights(result.text)
		print(json.dumps({"raw": result.text, "parsed": parsed, "usage": result.usage}, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
