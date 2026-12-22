# Agent and human contract

This is the single source of truth for how work is done in this repository.
Claude, Cursor, Copilot, Codex, opencode and Zed read this file directly.
Other agents are redirected to it by `CLAUDE.md`, `GEMINI.md`,
`.github/copilot-instructions.md` and `.cursor/rules/agents.mdc`.

## Start here

Read these before exploring; they exist so you do not re-derive them.

- `docs/NOTES.md` — environment, known traps and work in flight. It is loaded
  into every session automatically, so keep it to one page.
- `docs/ARCHITECTURE.md` — the module map and the "where do I put this" table.
- Then the one module the task names.

Do not open a session with `ls`, `find`, `tree` or `cat README.md`; that README
belongs to upstream Neural MMO, not this project. Do not read `.venv/`, `runs/`
or nmmo internals unless the task is about them. For anything broader than one
module, delegate the exploration to a sub-agent when your tool has one, and keep
its summary rather than its trace.

When you learn something durable — a trap, a working command, a constraint —
append one dated line to `docs/NOTES.md` in the same change. That write-back is
what makes the next session cheap.

`./mmo orient` prints the live state in one call: branch, dirty files, recent
commits, newest run artifacts and the work in flight.

## First run

A fresh clone is not ready until this passes:

```
python scripts/dev_setup.py
```

It creates the venv, installs dev dependencies, points git at the checked-in
hooks (`.githooks/`), generates the skill redirects, and runs `check.py --fast`.
The commit and push hooks find the venv when they run, so `git commit` and
`git push` need no activation, no wrapper and no exported paths. Do not run
`pre-commit install`: it bakes an absolute interpreter path into `.git/hooks`,
which is exactly the breakage `core.hooksPath` avoids.
Do not start work before it succeeds. Re-run it after changing `AGENTS.md`,
skills, hooks or dependencies. `python scripts/dev_setup.py --check` is the
non-mutating version used in CI.

The agent runs setup first even if the human forgets to ask. Claude Code gets
this from a `SessionStart` hook that calls `python scripts/dev_setup.py --agent`
(verify, repair if needed, restate the rules). Every other agent must run that
same command before its first read or edit, and must stop if it fails.

## Non-negotiables

- **Never run `git push`.** The human pushes, from their own terminal. Tool
  permissions in opencode and Claude Code deny it, and the pre-push hook runs
  in the human's shell.
- Never force-push, rewrite shared history, delete checkpoints or generated
  data, change the evaluation protocol, or commit secrets without explicit
  human instruction.
- **Never run `git commit` unless the human explicitly tells you to in that
  message.** Completing a task, passing checks, or an earlier instruction to
  "commit locally" in a general sense is not permission. Tool permissions in
  opencode and Claude Code deny it. When you are explicitly told to commit,
  make one logical change per commit.

## Rule enforcement

A rule without an enforcer is a reminder, not a guarantee. Know which kind you
are reading.

| Rule                                             | Enforced by                                                                                            | Strength                                                            |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- |
| Agent never pushes                               | `.opencode/opencode.json`, `.claude/settings.json` deny `git push`; the hook runs in the human's shell | Hard for those agents                                               |
| Agent never commits without explicit instruction | `.opencode/opencode.json`, `.claude/settings.json` deny `git commit`                                   | Hard for those agents; rule only for Cursor, Copilot, Codex and Zed |
| No force-push or hard reset                      | Same permission files                                                                                  | Hard for those agents                                               |
| No secrets in a commit                           | `detect-secrets` pre-commit hook and `.secrets.baseline`                                               | Hard                                                                |
| Format and lint pass                             | ruff in pre-commit and `check.py`                                                                      | Hard                                                                |
| Module dependencies and no cycles                | `tach check` in `check.py`                                                                             | Hard                                                                |
| Fast tests pass                                  | `pytest tests/fast` in `check.py`                                                                      | Hard                                                                |
| No unbounded foreground shell or background job  | `.opencode/plugins/run-guard/` caps shell timeout at 300 s and rejects `timeout:0`/background/`&`       | Hard for OpenCode; rule elsewhere                                   |
| Long and paid runs are bounded and durable       | `scripts/job.py` detached supervisor + `llm_harness/runlog.py` logs/caps/checkpoints; `run-long-job` skill | Wrapper for all agents; agent rule elsewhere                        |
| Setup verified before work                       | `dev_setup.py --agent` via `SessionStart` (Claude Code); explicit first action for other agents        | Hard for Claude Code; rule elsewhere                                |
| Changed lines have tests                         | advisory `diff-cover` and the review checklist                                                         | Advisory                                                            |
| Plan approved before non-trivial work            | `plan-change` skill and the human                                                                      | Advisory                                                            |
| One logical change per commit                    | review checklist and the human                                                                         | Advisory                                                            |
| Generated data is never hand-edited              | review checklist                                                                                       | Advisory                                                            |

## Keep diffs small and efficient

Keep the diff as small and efficient as possible for what the user told you to
do. Change only what the task requires: no drive-by refactors, no unrelated
formatting, no extra files, and no scope expansion beyond the request. Prefer
the smallest change that fully solves the task.

For human-readable code: one concern per change; small functions with shallow
nesting; no speculative helper until it has two real call sites; no reformatting
of untouched code; comments explain why, not what; new public functions have
type hints and a docstring; tests land with the behavior they cover. If you
cannot explain every changed line, simplify it before hand-off.

## Decision rule

Use judgment only for local implementation details. Everything else is a
decision for the human.

1. **Ask first, with options and a recommendation**, before: adding a
   dependency, changing a public API, data format or config schema, changing
   module boundaries, changing training or evaluation semantics, deleting or
   rewriting existing code, or changing config defaults.
2. **Proceed and report** for: local implementation details, naming,
   formatting, tests for your own change, and refactors confined to the
   function you are already editing.
3. **Stop and ask explicitly** for anything irreversible or high risk.

If two reasonable approaches are close, do not pick one silently. Present both,
state the trade-off, and recommend one. State your assumptions in the plan.

## Working agreement

- For any change larger than a typo or one line, use the `plan-change` skill:
  read the code, propose exact files and functions, alternatives, risks, test
  plan and open questions, then wait for approval. Do not edit before approval.
- Implement in small steps. Show the diff after each step.
- Keep the diff as small and efficient as possible for what the user told you
  to do. Split unrelated work into separate changes instead of bundling it.
- One logical change per commit. No drive-by refactors, no unrelated
  formatting, no "while I was here" changes.
- If a request is ambiguous, ask. Do not guess and do not hide the guess.
- Never claim a check passed without running it.

## Definition of done

- `./mmo check_full` passes.
- The change is covered by a fast test, or the gap is explained in the PR brief.
- The approved plan is implemented with no scope drift.
- The PR brief is filled in: what and why, how verified, what is uncertain,
  where to focus review.
- The human can explain every changed line. If they cannot, stop and explain
  it before they commit.

## Commands

`./mmo` is the entry point for every task. It starts the project venv, so
nobody types `.venv/bin/python` or remembers which script holds a task.
`./mmo --list` prints this table; any `.py` path or `.venv/bin` tool also works.
On Windows, run `.\mmo.cmd` from cmd or PowerShell, or `./mmo` from Git Bash;
the tasks, arguments and exit codes are identical.

```
./mmo setup                    # one-time setup
./mmo setup --agent            # verify/repair setup, restate rules
./mmo setup_check              # non-mutating setup check (CI)
./mmo check                    # commit-time checks (check.py --fast)
./mmo check_full               # push-time checks
./mmo fix                      # apply ruff fixes
./mmo fast_tests               # fast tests only
./mmo slow_tests               # model/GPU tests, manual
./mmo skills                   # regenerate redirects; --check for CI
./mmo orient                   # live state + work in flight
./mmo job submit --name eval --max-wall 3600 -- ./mmo scripts/eval_official.py ...
./mmo job status <run-id>      # or: ./mmo job wait <run-id> --timeout 30
./mmo scripts/play_systemone.py --agents 8 --ticks 100
./mmo tach show --web          # dependency graph
```

Never run long or credit-spending work in a foreground shell call, with
`timeout: 0`, or with `background: true`. Submit it through `./mmo job submit`
and poll with bounded `job wait --timeout 30`; follow the `run-long-job` skill.
Paid runs require a call cap and durable JSONL logging (`llm_harness/runlog.py`)
so a crash or billing cutoff leaves resumable data and repeated units are safe.

## Architecture map

| Area                                 | Responsibility                                                        |
| ------------------------------------ | --------------------------------------------------------------------- |
| `agent_zoo/`                         | Policies, recurrent models and reward wrappers, one package per agent |
| `reinforcement_learning/`            | Environment, PufferLib training loop, stats wrapper                   |
| `curriculum_generation/`             | Task encoder, task sampler, manual curricula                          |
| `neurips23_evaluation/`              | Held-out evaluation tasks                                             |
| `analysis/`                          | Offline result processing                                             |
| `train.py`, `evaluate.py`            | Entry points only                                                     |
| `config_utils.py`, `torch_compat.py` | Pure helpers                                                          |

`docs/ARCHITECTURE.md` has the full map, allowed dependencies and "where do I
put this" table. `tach.toml` enforces the dependency graph mechanically.

Where to add things:

- New policy: `agent_zoo/<name>/` with `Policy`, `Recurrent`, `RewardWrapper`.
- New curriculum task: `curriculum_generation/manual_curriculum.py`.
- New environment wrapper: `reinforcement_learning/`.
- New evaluation metric: `analysis/`.

Known traps:

- No CPU training: `train.py` exits at import when CUDA is unavailable. Keep
  pure logic in importable modules such as `config_utils.py`.
- `reinforcement_learning/clean_pufferl.py` is copied from PufferLib 0.7. Do
  not reformat or modernize it.
- Tabs, line length 100. Ruff owns formatting; never hand-fight it.
- `curriculum_with_embedding.pkl` is generated data. Tests write to `tmp_path`.
- The review checklist lives in `.agents/review/checklist.md`.

## Skills

Skills are procedures, not prose. They live in `.agents/skills/` and are
redirected into agent-specific directories by `scripts/sync_skills.py`.

- `setup` — run the one-command bootstrap and diagnose failures.
- `plan-change` — produce an implementation plan and wait for approval.
- `review-change` — review the diff against the checklist without editing.
- `run-long-job` — submit long or paid work detached with caps, logs and checkpoints.
- `ship` — run the gate, prepare commits and the PR brief, then stop.

## Commit and PR format

Use `.gitmessage` (`Why / What / Verified / Risk`) as the commit body.
Use `.github/pull_request_template.md` for the PR. The four sections are
mandatory: what and why, how verified, what is uncertain, where to focus.
