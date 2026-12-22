---
name: run-long-job
description: Run long, detached or credit-spending work under the job runner with durable logs, caps, checkpoints and bounded polling. Use for evals, training, data collection or any command that may exceed a short shell call.
---

# Run a long or paid job

Never hold a foreground shell call open for long-running work. The repository
ships `./mmo job` (`scripts/job.py`) to detach, bound, log and supervise it.

## Steps

1. Decide the wall budget. `--max-wall` is mandatory in practice; the default
   is 600 s. Pass a realistic bound (for example `--max-wall 3600` for one
   official eval episode or `--max-wall 10800` for a full 4-episode run).
2. For any run that spends API credits, set `--max-calls` (required for Jev
   evals) and pass the same cap to the script. Never run a paid command with an
   unlimited call budget.
3. Submit and return immediately:

   ```sh
   ./mmo job submit --name eval-official --max-wall 10800 -- \
     ./mmo scripts/eval_official.py --policy jev --out-dir runs/eval/jev-seed1 \
     --max-calls 25000
   ```

   The command prints a run id and returns; artifacts live in
   `runs/jobs/<run-id>/` (`manifest.json`, `job.log`, `heartbeat.json`). The
   script also writes its own durable run directory under `--out-dir`.
4. Monitor only with bounded calls:

   ```sh
   ./mmo job status <run-id>
   ./mmo job wait <run-id> --timeout 30
   ```

   `wait` returns quickly; repeat it instead of blocking. Exit code 3 means
   still running, 1 failed/timeout/stalled, 0 succeeded.
5. If a run stops (worker crash, `402` billing error, call cap, timeout),
   inspect `manifest.json` and the run directory. Completed units remain on
   disk; continue with `--resume` on the same `--out-dir` when the script
   supports it. Never delete the previous run directory or restart from scratch
   without checking what is already logged.
6. Work inside the job should call `RunLog.heartbeat()` on a schedule and
   append paid interactions through `CallRecorder`/`RunLog` so a timeout or
   crash leaves usable data.

## Rules

- Never pass `timeout: 0` or `background: true` to the shell tool; the
  repo-local OpenCode plugin rejects both, and foreground timeouts are capped
  at 300 s.
- Never use shell `&`, `nohup` or `setsid` directly for long work; use
  `./mmo job submit`.
- A paid run without `--max-calls` is an error, not a speedup.
- Poll with `job wait --timeout 30` or shorter, never a long unbroken wait.
