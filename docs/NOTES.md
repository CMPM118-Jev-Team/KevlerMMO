# Notes — environment, traps, work in flight

One page, on purpose: this file is loaded into every session, so every line
costs attention. `AGENTS.md` has the rule.

Bullets are dated. Prune anything older than two weeks; anything longer belongs
in `docs/ARCHITECTURE.md` or a report under `docs/`.

## Environment

- `.venv` is Python 3.10 with torch 2.14 (CUDA 13). `train.py` exits at import
  without CUDA, so keep pure logic importable. (2026-12-15)
- Kev needs Python 3.12–3.13 and torch < 2.9, so it cannot use `.venv`. Use a
  separate `uv` environment (e.g. the `kev` project): `uv run python -m kev.train ...`. (2026-12-15)
- One RTX 4080 with 16 GB, shared with the desktop session. Check `nvidia-smi`
  before training; several GB are usually already in use. (2026-12-15)
- `runs/` is gitignored and holds large JSONL logs; query them with a script;
  never read one into context. `training/` is the ignored data/tooling folder
  for Kev experiments (see `training/README.md`). (2026-12-22)
- `./mmo` is the entry point for every command; it starts `.venv` and dispatches
  tasks, scripts and tools. Never type `.venv/bin/python`. (2026-12-15)
- Git hooks are the checked-in `.githooks/`, wired with `core.hooksPath`, so
  `git commit` and `git push` need no activation. Never run `pre-commit
  install`: it bakes an absolute interpreter into `.git/hooks` that dies with
  the worktree. (2026-12-15)
- Windows uses `.\mmo.cmd` from cmd or PowerShell; `./mmo` and the hooks assume
  a POSIX shell (Git Bash ships one). `.gitattributes` pins LF for `mmo` and
  `.githooks/`; CRLF breaks their shebangs. (2026-12-15)
- The diff-budget gate and `./mmo budget` task were removed (2026-12-17). Keep
  diffs small by the rule in `AGENTS.md`, not a checker.

## Traps

- The running OpenCode server keeps its launch-time `TYPESAFE_API_KEY`; editing
  `~/.bashrc` does not update its child shells. For Jev commands, read the key
  from `~/.config/environment.d/99-typesafe-api-key.conf` or restart OpenCode.
  (2026-12-20)
- `policies/yaofeng_200M.pt` unpickles `agent_zoo.yaofeng.policy`; the restored
  compatibility module loads it for `training/collect_yaofeng.py`.
  `policies/takeru_*.pt` were removed (unpicklable). (2026-12-22)
- `curriculum_with_embedding.pkl`, `*.metadata.pkl`, `runs/`, `.coverage` and
  `coverage.xml` are generated. Never hand-edit them.
- `maps/` terrain is cached; `MAP_FORCE_GENERATION = False` means a missing map
  is an error, not a five-minute fractal regeneration.
- `llm_harness` may not import first-party modules (`tach.toml`). nmmo imports
  stay in `adapter.py`, `combat.py` and `env.py`, which keeps fast tests offline.
- Jev `plan` control costs roughly 13k calls per 1024-tick episode; `direct` is
  about 10x that. Set a spend cap before a benchmark run. (2026-12-15)
- nmmo executes Buy (priority 20) before Sell (priority 70), so a listing cannot
  be bought on the tick it is posted. `_market_history` consumes Event rows
  incrementally per realm, resetting when the table's id allocator changes, and
  `_sales` matches a buy to the latest listing of its item id only when seller,
  type, level, quantity, price and tick window agree. (2026-12-16)
- `state["map"]` is one compact string from `perception.render_map_state`:
  dynamic legend, 15 glyph rows, then 8 spatial fact lines. All 16 material
  glyphs are injective (`_ ~ = . % f # s o u * d C w h F`). `render_map` still
  returns only the 15-row grid; there is no `map.rows`/`map.legend` dict. (2026-12-20)
- `render_map` draws `@` over the agent's own tile, so the `full-json` state hid
  what the agent stood on while the plan runner reads the raw tile: Jev's
  low-food `stay` was unlearnable for a direct policy (on `f`: 82% stay, 1.5%
  move; on `.`: 31% stay, 55% move). `to_state` now carries `you.tile` (the map
  glyph of the tile under `@`); `training/add_standing_tile.py` derives it for
  old records offline from the nearest window that reveals the tile. (2026-12-19)
- Direct-action eval agents spawn with an empty inventory and food 100 that
  drops 5/tick, so survival is standing on Foliage (`f`) and the other
  auto-harvest skills; a policy that drifts off foliage starves at tick 25.
  (2026-12-19)
- In the single-tick `full-json` state, yaofeng's move direction is its
  recurrent heading, so direct BC gets move_direction ~0.30 accuracy (4-way
  random 0.25) and action accuracy ~0.81. `state.history` is in the schema but
  no strategy populates it (always empty). (2026-12-19)

## In flight

- (2026-12-22) Kev plan is the active line. Cleaned v10 plan data: 49,129
  records (30k train / 2k val / 17k held out); r13 is the selected checkpoint
  (`DecisionModels/Kev-ft-plan-r13/`). Official one-episode PvE:
  **31.92** (seed 1, 16,165 calls, 0 errors; survival 0.542, market 0.784,
  skill 0.384, combat 0.250, item 0.163, exploration 0.250). r14 was rejected
  (3-seed representative mean 21.51 vs r13 32.15). The one-episode protocol is
  the canonical Kev benchmark; `training/` holds the reusable pipeline.
- (2026-12-22) Shared checkpoints live in gitignored `DecisionModels/`:
  `Kev-base` (stock `jaredpalmer/kev-0.8b`) and `Kev-ft-plan-r13`; r11 was
  dropped. `./mmo download_models` syncs the team's public Google Drive folder
  with no API key, skipping files whose sizes already match.
- (2026-12-21) Long or paid runs go through `./mmo job submit --name ...
  --max-wall ... -- <cmd>` and only bounded `./mmo job wait <id> --timeout 30`
  polling; the repo OpenCode plugin caps foreground shell timeouts at 300 s and
  rejects `timeout: 0`, `background: true` and trailing `&`. `RunLog` and
  `CallRecorder` (`llm_harness/runlog.py`) journal every paid call, checkpoint
  episodes, enforce call caps, stop on 401/402/403 and resume completed units.
  Jev evals require `--max-calls`; canonical script is
  `scripts/eval_official.py --resume` (artifacts under its `--out-dir`). (2026-12-21)
- (2026-12-15) yaofeng_200M measured once: 4 PvE episodes, seed 1, weighted
  score 32.28, mean task progress 0.285, mean length 600/1024. Preliminary;
  remeasure over 32 episodes before claiming parity.

## Useful commands

```
./mmo orient                           # live git state + work in flight
./mmo check                            # commit-time gate
./mmo check_full                       # push-time gate
./mmo fast_tests                       # pytest tests/fast -q
./mmo scripts/eval_official.py --policy kev --episodes 1 --seed 1 --out-dir runs/eval/<name>
./mmo scripts/eval_official.py --policy jev --episodes 1 --seed 1 --max-calls N --out-dir runs/eval/<name> --resume
./mmo job submit --name eval --max-wall 3600 -- ./mmo scripts/eval_official.py --policy kev --out-dir runs/eval/<name>
./mmo eval <policy-dir> pve -n 4 --debug
./mmo scripts/play_systemone.py --agents 8 --ticks 100
```

`./mmo --list` shows every task. Anything that is not a task can be called by
path (`./mmo scripts/orient.py`) or by tool name (`./mmo ruff check .`). Never
type `.venv/bin/python`; `./mmo` is the entry point. The canonical Kev
benchmark needs a Kev server on `127.0.0.1:8008` and uses the start-kit
`RewardWrapper` and official PvE config at seed 1, one episode.
