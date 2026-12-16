# Contributing

This project is developed mostly by AI agents. `AGENTS.md` is the contract for
agents and humans alike. Read it first.

## Setup

```
python scripts/dev_setup.py
```

This works on Linux, macOS and Windows. It creates `.venv`, installs dev
dependencies, points git at the checked-in hooks (`.githooks/`), sets the commit
template, and generates skill redirects. Re-run it after changing
`AGENTS.md`, skills, hooks or dependencies. `python scripts/dev_setup.py --agent`
verifies setup and repairs it when broken; Claude Code runs that automatically
at every session start.

Once `.venv` exists, `./mmo` is the entry point: it starts the venv and
dispatches tasks, scripts and tools (`./mmo --list`). The first setup is the one
exception, because it has to run before `.venv` exists.

## Platforms

Linux, macOS and Windows. `./mmo` is a POSIX shell script and works on Linux,
macOS and Git Bash; on Windows use `.\mmo.cmd` from cmd or PowerShell, or
`python scripts\devcli.py`. The hooks run under Git for Windows' own shell and
need no activation. `.gitattributes` pins the line endings of `mmo`,
`mmo.cmd` and `.githooks/`, because a CRLF checkout turns a shebang into a bad
interpreter.

## Workflow

1. Ask your agent for a plan before non-trivial work. Approve it before code
   is written.
2. Implement in small steps and review each diff.
3. Run `./mmo check_full` before pushing.
4. Commit with the `.gitmessage` sections: Why, What, Verified, Risk.
5. Run `git push` yourself. Agents never push.

## What the hooks do

The hooks live in `.githooks/` and git reaches them through `core.hooksPath`, set
by `scripts/dev_setup.py`. Each one finds `.venv` when it runs, so `git commit`
and `git push` work with no activation and no wrapper. Do not run
`pre-commit install`: it writes an absolute interpreter path into `.git/hooks`,
which breaks as soon as the venv moves. Re-run `./mmo setup` after the venv is
recreated.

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
./mmo check          # quick (check.py --fast)
./mmo check_full     # what the push hook runs
./mmo fix            # apply ruff fixes
./mmo fast_tests     # no GPU, no model download
./mmo slow_tests     # needs a GPU and downloads a model
./mmo tach show --web  # dependency graph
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
./mmo skills
./mmo setup_check
```

## Review

The checklist is `.agents/review/checklist.md`. Reviews must name a file and
line. Style issues that ruff catches are out of scope for human review.
