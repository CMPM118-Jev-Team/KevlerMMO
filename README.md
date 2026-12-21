![figure](https://neuralmmo.github.io/_static/banner.jpg)

# ![icon](https://neuralmmo.github.io/_build/html/_images/icon.png) Welcome to the Platform!

[![PyPI version](https://badge.fury.io/py/nmmo.svg)](https://badge.fury.io/py/nmmo)
[![](https://dcbadge.vercel.app/api/server/BkMmFUC?style=plastic)](https://discord.gg/BkMmFUC)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/cloudposse.svg?style=social&label=Follow%20%40jsuarez5341)](https://twitter.com/jsuarez5341)

[Documentation](https://neuralmmo.github.io "Neural MMO Documentation") is hosted by github.io.

## Installation

This project requires **Python 3.10** and a GPU (NVIDIA CUDA or AMD ROCm); CPU is not supported. The easiest way to set it up is with [uv](https://docs.astral.sh/uv/):

```
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv
uv pip install -e .[dev]
source .venv/bin/activate
```

On AMD GPUs, install the ROCm build of PyTorch afterwards:

```
uv pip install torch --index-url https://download.pytorch.org/whl/rocm6.3
```

## Training

To test if the installation was successful (with the `--debug` mode), run the following command:

```
python train.py --debug --no-track
```

To log the training process, edit the wandb section in `config.yaml` and remove `--no-track` from the command line. The `config.yaml` file contains various configuration settings for the project.

### Agent zoo and your custom policy

The baseline model is `neurips23_start_kit` under the `agent_zoo` directory; use it with the `-a` argument.

```
python train.py -a neurips23_start_kit
```

You can also create your own policy by creating a new module under the `agent_zoo` directory, which should contain `Policy`, `Recurrent`, and `RewardWrapper` classes.

## Replay generation

The `policies` directory contains a set of trained policies. For your models, create a directory and copy the checkpoint files to it. To generate a replay, run the following command:

```
python train.py -m replay -p policies
```

The replay file ends with `.replay.lzma`. You can view the replay using the [web viewer](https://kywch.github.io/nmmo-client/).

## Evaluation

The evaluation script supports the pvp and pve modes. The pve mode spawns all agents using only one policy. The pvp mode spawns groups of agents, each controlled by a different policy.

To evaluate models in the `policies` directory, run the following command:

```
python evaluate.py policies pvp -r 10
```

This generates 10 results json files in the same directory (by using `-r 10`), each of which contains the results from 200 episodes. Then the task completion metrics can be viewed using:

```
python analysis/proc_eval_result.py policies
```

## LLM harness

`llm_harness/` lets a **System One decision model** — TypeSafe's Jev, or
anything else speaking the same API — play Neural MMO. It talks to `nmmo.Env`
directly instead of going through PufferLib, so it runs on CPU.

A decision model never writes text. It answers typed questions against a
`state` and returns a choice, a probability or a score. So the harness is not a
prompt loop:

- `llm_harness/perception.py` — compiles an observation into the JSON `state`,
  including the legal menu, and renders a prose view for humans.
- `llm_harness/actions.py` — turns the action masks into a short legal menu,
  without the price an item last went unsold at (until it sells; 1 gold always stays).
- `llm_harness/plans.py` — the plan menu. Jev's main question is which plan to
  follow; trades of one type are a single entry, with the item, price or person
  asked in follow-up questions of the same request. Every answer comes from the
  legal menu, so there is nothing to parse.
- `llm_harness/systemone.py` — stdlib HTTP client for `POST /v1/systemone`,
  with retries and usage accounting. No new dependency.
- `llm_harness/policy.py` — a thin coordinator: it holds per-agent decision
  state, builds a prompt and makes one model call when the decision strategy asks.
- `llm_harness/decisions/` — swappable decision strategies. `plan` (default) has
  Jev pick a plan that `runner.py` carries out over several ticks; `direct` has
  Jev choose a legal action every tick, like an RL model, for distillation.
- `llm_harness/prompts/` — composable prompt strategies. The `full-json`
  strategy sends today's exact request; it holds one question builder per
  decision kind, so new views, question wordings and enrichers (memories,
  personality) plug in without changing the policy.
- `llm_harness/adapter.py`, `llm_harness/env.py` — the nmmo boundary.

The API key is read from `TYPESAFE_API_KEY`. It is never logged.

Play an episode:

```
python scripts/play_systemone.py --agents 8 --ticks 100
```

Agents are queried concurrently. Every agent-tick is written to
`runs/systemone-<timestamp>.jsonl` with the action, the plan, why Jev was asked,
the answer confidence, the reward, the token counts and, on model-asked ticks,
the exact `state`, `questions`, prompt `strategy` and `decision_strategy` that
were sent. The run ends with calls, tokens, an estimated cost and p50/p95
latency.

`--decision-strategy plan` and `--prompt-strategy full-json` are the defaults
and reproduce the existing behavior. `--decision-strategy direct` asks every
tick and logs every prompt, which is the dataset a distillation run needs.
The two knobs are independent: the decision strategy declares a question kind
(`plan` or `action`) and the prompt strategy supplies the wording for it, so a
compressed-wording prompt can be tried with either decision strategy.

No API and no key are needed to exercise the plumbing:

```
python scripts/play_systemone.py --dry-run --show-state
python scripts/smoke_llm_env.py --show-prompt     # random actions, no model
```

### Live debug view

```
python scripts/play_systemone.py --agents 8 --ticks 100 --debug
```

Open <http://127.0.0.1:8765/> while it runs. The page shows the 15x15 local
map with the agents overlaid, the vitals and task, and four tabs for this
agent-tick: **Prompt** (the exact `state` and `questions` sent), **Response**
(the answers, chosen action and confidence), **Latency** (sparkline, p50/p95
and token counts) and **History** (recent actions). Pause, Step +1, a speed
slider, an agent selector and a frame scrubber are all live; the server binds
only to 127.0.0.1 and needs no extra package.

The view stays up after the episode so you can scrub through it; press Ctrl-C
to stop it, or pass `--no-hold` to exit immediately. It works with `--dry-run`
too, and combines with `--replay`.

### Watch it

Neural MMO 2.1 has no live renderer (`nmmo.render` ships only a stub), so an
episode is recorded and then replayed in the browser:

```
python scripts/play_systemone.py --agents 8 --ticks 100 --replay
```

That writes `runs/systemone-<timestamp>.replay.lzma` next to the JSONL log.
Open <https://kywch.github.io/nmmo-client/>, choose _upload a json / lzma
file_, and pick it. `--dry-run --replay` works without a key, and recording
costs nothing beyond a few kilobytes per tick.

The pure layers are covered by `tests/fast/test_llm_harness_*.py`, which import
neither nmmo nor the network.
