# Kev training pipeline

Reusable tooling for collecting, cleaning and validating fine-tuning data for
the Kev decision-model server, plus the representative selection eval. The
trainer itself runs in a separate Python 3.12–3.13 / torch < 2.9 environment
outside this repo (see `docs/NOTES.md`).

Generated data is never tracked. The tracked files are the scripts in this
directory; outputs go under gitignored subdirectories:

| Directory | Contents |
| --- | --- |
| `data/` | collected and cleaned JSONL datasets and splits |
| `runs/` | Kev trainer checkpoints and logs |
| `logs/` | collector and trainer shell logs |
| `results/` | eval and validation outputs |
| `archive/` | retired artifacts kept for reference |

Shared checkpoints live in the gitignored repo-root `DecisionModels/` folder:
`Kev-base` and `Kev-ft-plan-r13`. `./mmo download_models` mirrors the team's
Google Drive folder into it; upload model folders there instead of committing
them.

## Pipeline

1. **Collect plan decisions** — `collect_jev_plan.py --record plan` labels Jev's
   decisions on curriculum tasks. `collect_dagger.py` labels states Kev reaches;
   `collect_yaofeng.py` collects direct-action labels from the historical
   `policies/yaofeng_200M.pt` checkpoint (loaded through the restored
   `agent_zoo.yaofeng` compatibility module).
2. **Convert map states** — `convert_plan_state.py` rewrites pre-glyph records
   to the compact `render_map_state` string.
3. **Clean plan data** — `clean_plan_data.py` drops the follow-up questions for
   unchosen trade groups, validates labels against the plan id, removes
   duplicates and writes train/val/rest splits.
4. **Sample and mix** — `sample_plan_data.py weighted` draws decisions by
   duration weight; `sample_plan_data.py mix` merges `path[:count]` slices.
5. **Direct-action data** — `build_plan_dataset.py` turns logged plan decisions
   into weighted plan records; `build_direct_dataset.py` curates direct records;
   `add_standing_tile.py` recovers the tile under the agent.
6. **Validate and evaluate** against a Kev server on `127.0.0.1:8008`:
   - `./mmo training/validate_plan_fit.py --data training/data/jev-plan-v10-val2k-clean.jsonl --out training/results/validation/<name>-val2k.json`
   - `./mmo training/eval_representative.py --seed 1 --out training/results/representative/<name>-seed1.json` (3-seed panel mean is the selection metric)
   - The canonical benchmark is the one-episode official PvE run:
     `./mmo scripts/eval_official.py --policy kev --out-dir runs/eval/<name>`.

`training/pipeline.py` holds the pure cleanup, dedupe and split helpers; fast
tests live in `tests/fast/test_training_pipeline.py`.
