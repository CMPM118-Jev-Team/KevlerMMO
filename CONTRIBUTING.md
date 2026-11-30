# Contributing

This project is developed mostly by AI agents. `AGENTS.md` is the contract for
agents and humans alike. Read it first.

## Setup

```
python scripts/dev_setup.py
```

This works on Linux, macOS and Windows. It creates `.venv`, installs dev
dependencies, installs the pre-commit and pre-push hooks, sets the commit
template, and generates skill redirects. Re-run it after changing
`AGENTS.md`, skills, hooks or dependencies. `python scripts/dev_setup.py --agent`
verifies setup and repairs it when broken; Claude Code runs that automatically
at every session start.

## Workflow

1. Ask your agent for a plan before non-trivial work. Approve it before code
   is written.
2. Implement in small steps and review each diff.
3. Run `python scripts/check.py --full` before pushing.
4. Commit with the `.gitmessage` sections: Why, What, Verified, Risk.
5. Run `git push` yourself. Agents never push.

## What the hooks do

- **pre-commit**: ruff lint and format, secret scan, file hygiene, and a
  warning from the diff budget (400 lines / 12 files / 250 lines in one file).
  It never blocks a human commit; record any accepted exception in the PR brief.
- **pre-push**: `check.py --full` (ruff, tach, diff budget, fast tests, advisory
  diff coverage). This is the gate you asked for. `--no-verify` bypasses it, so
  CI is a signal only; the default branch is not protected.

The budget is hard for agents, soft for humans. Claude Code's `PreToolUse`
hook denies edits past the limit. A human who accepts the warning sets
`DIFF_BUDGET_LIFT=1` in their own shell (e.g. `DIFF_BUDGET_LIFT=1 claude`);
agents must never set it or weaken the checker.

## Checks

```
python scripts/check.py --fast         # quick
python scripts/check.py --full         # what the push hook runs
python scripts/check.py --fix          # apply ruff fixes
python -m pytest tests/fast -q         # no GPU, no model download
python -m pytest tests/slow -q -m slow # needs a GPU and downloads a model
.venv/bin/tach show --web              # dependency graph
```

Diff-cover currently reports changed-line coverage without blocking. It will
become a blocking gate only after the fast suite is mature.

## Agent configuration

There is one copy of the rules (`AGENTS.md`) and one copy of each skill
(`.agents/skills/<name>/SKILL.md`). Agents that read those paths directly need
no redirect. Claude, Cursor and Copilot get generated pointer files in
`.claude/skills/`, `.cursor/skills/` and `.github/skills/`. Zed, Codex and
opencode read `AGENTS.md` directly. Do not add a Zed `.rules` file: it would
shadow `AGENTS.md`.

After editing a skill, run:

```
python scripts/sync_skills.py
python scripts/dev_setup.py --check
```

## Review

The checklist is `.agents/review/checklist.md`. Reviews must name a file and
line. Style issues that ruff catches are out of scope for human review.
