@AGENTS.md

## Claude Code notes

- **First action, before reading or editing code:** the `SessionStart` hook runs
  `python scripts/dev_setup.py --agent`. If you do not see `[agent-bootstrap]
  Setup verified.` in the session context, run that command yourself and stop if
  it fails. After compaction the hook reprints the rules only.
- Never run `git push`. Never run `git commit` unless the human explicitly tells
  you in that message. The human pushes from their own terminal.
- Skills are in `.agents/skills/`. The files in `.claude/skills/` are generated
  redirects; edit the canonical files, then run `./mmo skills`.
