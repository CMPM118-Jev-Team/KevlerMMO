@AGENTS.md

## Claude Code notes

- **First action, before reading or editing code:** the `SessionStart` hook runs
  `python scripts/dev_setup.py --agent`. If you do not see `[agent-bootstrap]
  Setup verified.` in the session context, run that command yourself and stop if
  it fails. After compaction the hook reprints the rules only.
- Keep every change inside the reviewability budget in `AGENTS.md`: 400 changed
  lines, 12 files, 250 lines in any one file. A `PreToolUse` hook denies your
  edits past the limit; the warnings in `check.py` and at commit are for the
  human. Only a human may lift the gate with `DIFF_BUDGET_LIFT=1`. Never set it.
- Never run `git push`. Never run `git commit` unless the human explicitly tells
  you in that message. The human pushes from their own terminal.
- Skills are in `.agents/skills/`. The files in `.claude/skills/` are generated
  redirects; edit the canonical files, then run `python scripts/sync_skills.py`.
