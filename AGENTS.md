# Agent and human contract

This is the single source of truth for how work is done in this repository.
Claude, Cursor, Copilot, Codex, opencode and Zed read this file directly.
Other agents are redirected to it by `CLAUDE.md`, `GEMINI.md`,
`.github/copilot-instructions.md` and `.cursor/rules/agents.mdc`.

## First run

A fresh clone is not ready until this passes:

```
python scripts/dev_setup.py
```

It creates the venv, installs dev dependencies, installs the pre-commit and
pre-push hooks, generates the skill redirects, and runs `check.py --fast`.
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
| Diff stays reviewable                            | `diff_budget.py` fast gate + Claude `PreToolUse` hook; human lifts with `DIFF_BUDGET_LIFT=1`   | Agent-hard, human-soft                                               |
| Setup verified before work                       | `dev_setup.py --agent` via `SessionStart` (Claude Code); explicit first action for other agents        | Hard for Claude Code; rule elsewhere                                |
| Changed lines have tests                         | advisory `diff-cover` and the review checklist                                                         | Advisory                                                            |
| Plan approved before non-trivial work            | `plan-change` skill and the human                                                                      | Advisory                                                            |
| One logical change per commit                    | review checklist and the human                                                                         | Advisory                                                            |
| Generated data is never hand-edited              | review checklist                                                                                       | Advisory                                                            |

## Reviewability budget

A change must fit in one human's review sitting. `scripts/diff_budget.py`
enforces these limits in the fast gate and at pre-commit:

- 400 changed lines (additions + deletions) per commit.
- 12 files per commit.
- 250 changed lines in any single file.

Untracked but non-ignored files count; ignored/generated files do not. A rename
shows as a delete plus an add. The gate is hard for agents and soft for humans:
Claude Code's `PreToolUse` hook denies edits past the limit; the fast gate and
pre-commit hook only warn. A human who accepts the warning lifts the gate with
`DIFF_BUDGET_LIFT=1` in their own shell (e.g. `DIFF_BUDGET_LIFT=1 claude`) and
records the exception in the PR brief. Agents must never set that variable or
weaken the checker. Replay a past commit through the same limits with:
`git show --numstat --format= SHA | python scripts/diff_budget.py --from-numstat`.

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
- If the diff budget is exceeded, stop and split the work. Do not raise the
  limits, weaken the checker, or continue silently.
- One logical change per commit. No drive-by refactors, no unrelated
  formatting, no "while I was here" changes.
- If a request is ambiguous, ask. Do not guess and do not hide the guess.
- Never claim a check passed without running it.

## Definition of done

- `python scripts/check.py --full` passes.
- The change is covered by a fast test, or the gap is explained in the PR brief.
- The approved plan is implemented with no scope drift.
- The PR brief is filled in: what and why, how verified, what is uncertain,
  where to focus review.
- The human can explain every changed line. If they cannot, stop and explain
  it before they commit.

## Commands

```
python scripts/dev_setup.py            # one-time setup; --check for CI
python scripts/dev_setup.py --agent    # verify/repair setup, restate rules
python scripts/diff_budget.py          # reviewability gate (--staged at commit)
python scripts/check.py --fast         # commit-time checks
python scripts/check.py --full         # push-time checks
python scripts/check.py --fix          # apply ruff fixes
python scripts/sync_skills.py          # regenerate redirects; --check for CI
python -m pytest tests/fast -q         # fast tests only
python -m pytest tests/slow -q -m slow # model/GPU tests, manual
.venv/bin/tach show --web              # dependency graph
```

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
- `ship` — run the gate, prepare commits and the PR brief, then stop.

## Commit and PR format

Use `.gitmessage` (`Why / What / Verified / Risk`) as the commit body.
Use `.github/pull_request_template.md` for the PR. The four sections are
mandatory: what and why, how verified, what is uncertain, where to focus.
