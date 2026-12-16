# Notes — environment, traps, work in flight

One page, on purpose: this file is loaded into every session, so every line
costs attention. `AGENTS.md` has the rule.

Bullets are dated. Prune anything older than two weeks; anything longer belongs
in `docs/ARCHITECTURE.md` or a report under `docs/`.

## Environment

- `.venv` is Python 3.10 with torch 2.14 (CUDA 13). `train.py` exits at import
  without CUDA, so keep pure logic importable. (2026-12-15)
- Kev needs Python 3.12–3.13 and torch < 2.9, so it cannot use `.venv`. Use a
  separate `uv` environment: `uv run python -m kev.train ...`. (2026-12-15)
- One RTX 4080 with 16 GB, shared with the desktop session. Check `nvidia-smi`
  before training; several GB are usually already in use. (2026-12-15)
- `runs/` is gitignored and holds ~480 MB of JSONL logs; single files are
  10–45 MB. Query them with a script; never read one into context. (2026-12-15)
- `./mmo` is the entry point for every command; it starts `.venv` and dispatches
  tasks, scripts and tools. Never type `.venv/bin/python`. (2026-12-15)
- Git hooks are the checked-in `.githooks/`, wired with `core.hooksPath`, so
  `git commit` and `git push` need no activation. Never run `pre-commit
  install`: it bakes an absolute interpreter into `.git/hooks` that dies with
  the worktree. (2026-12-15)
- Windows uses `.\mmo.cmd` from cmd or PowerShell; `./mmo` and the hooks assume
  a POSIX shell (Git Bash ships one). `.gitattributes` pins LF for `mmo` and
  `.githooks/`; CRLF breaks their shebangs. (2026-12-15)

## Traps

- `policies/yaofeng_200M.pt` unpickles `agent_zoo.yaofeng.policy`, deleted in
  3725370. Restore a loader module or shim it before `evaluate.py`. (2026-12-15)
- `scripts/play_systemone.py` drops the `_info` dict, so the state the model
  sees has `--task-text` (default `Eat 3 food.`) and progress 0 instead of the
  real task. JSONL `reward` is now real; the state's is not. Any benchmark from
  those logs is invalid until task text, progress and reward reach `snapshot()`.
  (2026-12-15)
- `curriculum_with_embedding.pkl`, `*.metadata.pkl`, `runs/`, `.coverage` and
  `coverage.xml` are generated. Never hand-edit them.
- `maps/` terrain is cached; `MAP_FORCE_GENERATION = False` means a missing map
  is an error, not a five-minute fractal regeneration.
- `llm_harness` may not import first-party modules (`tach.toml`). nmmo imports
  stay in `adapter.py`, `combat.py` and `env.py`, which keeps fast tests offline.
- Jev `plan` control costs roughly 13k calls per 1024-tick episode; `direct` is
  about 10x that. Set a spend cap before a benchmark run. (2026-12-15)

## In flight

- (2026-12-15) Fine-tuning Kev-0.8B to beat Jev in Neural MMO: plan-level first,
  then direct control distilled from yaofeng plus DAgger. Blocked on decisions
  about the benchmark, Jev budget, harness permission and the parity target.
- (2026-12-15) The benchmark is not honest yet: task text is hardcoded and
  progress and reward never reach the state. Fix that before any comparison.
- (2026-12-15) yaofeng_200M measured once: 4 PvE episodes, seed 1, weighted
  score 32.28, mean task progress 0.285, mean length 600/1024. Preliminary;
  remeasure over 32 episodes before claiming parity.

## Useful commands

```
./mmo orient                           # live git state + work in flight
./mmo check                            # commit-time gate
./mmo check_full                       # push-time gate
./mmo fast_tests                       # pytest tests/fast -q
./mmo eval <policy-dir> pve -n 4 --debug
./mmo scripts/play_systemone.py --agents 8 --ticks 100
```

`./mmo --list` shows every task. Anything that is not a task can be called by
path (`./mmo scripts/orient.py`) or by tool name (`./mmo ruff check .`). Never
type `.venv/bin/python`; `./mmo` is the entry point.
