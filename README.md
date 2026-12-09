# drums-verifiers

[![PyPI](https://img.shields.io/pypi/v/drums-verifiers)](https://pypi.org/project/drums-verifiers/)
[![CI](https://github.com/Drums-Labs/drums-verifiers/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Drums-Labs/drums-verifiers/actions/workflows/ci.yml)

Drums desktops as an environment for [verifiers](https://github.com/PrimeIntellect-ai/verifiers) and
[prime-rl](https://github.com/PrimeIntellect-ai/prime-rl). Each rollout gets its own isolated Linux desktop with an
OSWorld-style task. The model acts through `computer_*` tools and sees a screenshot after every action. The reward
is the task's own checker, and an episode from a broken desktop is dropped instead of being scored.

## Install

Python 3.11+.

```bash
pip install drums-verifiers
```

## Try it without a Drums host

The repo ships a fake drumsd and a scripted stand-in for the model, so you can run the whole path on a laptop. From a
clone, after `pip install -e ".[test]"`:

```bash
echo t0k > /tmp/drums-token
python tests/fake_drumsd.py 7070 t0k &
python examples/mock_policy.py --port 8011 &

export DRUMS_URL=http://127.0.0.1:7070 DRUMS_TOKEN_FILE=/tmp/drums-token MOCK_KEY=x
vf-run drums-verifiers -m mock -n 1 -r 2 --client.base-url http://127.0.0.1:8011/v1 --client.api-key-var MOCK_KEY
```

Two rollouts run: a random probe that scores 0 and a scripted solve that scores 1, so you should see `mean reward 0.500`.
Set `DRUMS_RECORD=/tmp/records.jsonl` to get one JSON line per scored rollout.

## Use it with a real host

Point `DRUMS_URL` and `DRUMS_TOKEN_FILE` (or `DRUMS_TOKEN`) at a drumsd host (v0.2.0+), then use a real model
endpoint with `vf-run`, or add it to a prime-rl config:

```toml
[[orchestrator.train.source]]
name = "drums"
env.taskset.id = "drums-verifiers"
env.taskset.task_ids = ["e0df059f-28a6-4169-924f-b9623e7184cc"]   # OSWorld task ids
env.agent.max_turns = 15
env.fork_n = 8              # optional: fork 8 copies of one reached state, as one GRPO group
```

With `fork_n = N`, use `group_size = 1`. A complete config is in
[examples/rl-drums-fork.toml](https://github.com/Drums-Labs/drums-verifiers/blob/main/examples/rl-drums-fork.toml). Guide:
[prime-rl and verifiers](https://console.drums.run/docs/guides/prime-rl-and-verifiers).

## What else is here

- **How rewards are handled.** Which episodes get dropped, the reward audit, and what goes in each trace:
  [docs/how-it-works.md](https://github.com/Drums-Labs/drums-verifiers/blob/main/docs/how-it-works.md).
- **A task generator.** `drums_tasks` builds seeded tasks for LibreOffice, Chrome, GIMP, VS Code and file work, each
  with a checker, a second independent checker, and near-miss solutions to prove the checker is strict:
  [docs/task-factory.md](https://github.com/Drums-Labs/drums-verifiers/blob/main/docs/task-factory.md).
- **Training on your own GPUs.** Full-parameter GRPO with prime-rl on your own Modal account or an 8-GPU Linux box:
  [docs/train-on-your-gpus.md](https://github.com/Drums-Labs/drums-verifiers/blob/main/docs/train-on-your-gpus.md).
- **Other trainers.** `drums_adapters` has a verl tool and agent loop and a SkyRL environment (extras `verl` and
  `skyrl`).

## Development

```bash
pip install -e ".[test]"
ruff check .
python -m pytest tests
```

Nothing in `tests/` needs a real host. The task generator needs its own venv. That setup, plus what is stable and
what may change: [docs/development.md](https://github.com/Drums-Labs/drums-verifiers/blob/main/docs/development.md). See also [CONTRIBUTING.md](https://github.com/Drums-Labs/drums-verifiers/blob/main/CONTRIBUTING.md) and
[SECURITY.md](https://github.com/Drums-Labs/drums-verifiers/blob/main/SECURITY.md).

## License

Apache-2.0, see [LICENSE](https://github.com/Drums-Labs/drums-verifiers/blob/main/LICENSE). `src/drums_verifiers/scalecua.py` is adapted from
[SCALE-CUA](https://github.com/THUDM/SCALE-CUA) (Apache-2.0); the file records the changes.
