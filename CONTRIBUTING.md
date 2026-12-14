# Contributing to drums-verifiers

This package has three parts: the verifiers / prime-rl environment (`src/drums_verifiers`), the adapters for verl
and SkyRL (`src/drums_adapters`), and the task factory (`src/drums_tasks`: seeded task families, their scripted
solutions, the lab verifier `drums_t6.py`, and the validator that proves every task on a live drumsd host). The
rules below apply to all three.

## Set up

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[test]' ruff              # this package, verifiers at the pinned commit, drums-sdk from PyPI, pytest
```

The factory's generator has its own venv, because its pins must match drumsd's checker venv exactly (that is what
makes a build byte-identical on any machine) and one of them conflicts with prime-rl:

```bash
python3 -m venv .venv-factory
.venv-factory/bin/pip install -r t6/requirements-factory.txt pytest pytest-asyncio
.venv-factory/bin/pip install -e . --no-deps
```

(`pymupdf`, `pypdf` and `pandas` in that file are the checker venv's parsers that the redundant checkers use; every
version is drumsd's `install/osw-requirements.lock`. CI's "task factory and checkers" job builds this same venv.)

### The `factory` extra and prime-rl

`.[factory]` pins `pillow==11.0.0` (drumsd's `install/osw-requirements.lock`); prime-rl's `renderers[multimodal]`
needs `pillow>=12.2.0`. The two cannot share a venv, and relaxing the factory pin is not a fix: the generator draws
images with Pillow, so a different Pillow changes the bytes of the tasks and their sha256 in `index.json`. Keep the
factory in `.venv-factory` and prime-rl in its own environment; the generated `tasks.jsonl` is what crosses between
them. If drumsd's checker venv ever moves to Pillow 12, bump the pin here and `GENERATOR_VERSION` together.

## Run the tests

```bash
ruff check .                                       # what CI runs first
python -m pytest tests                             # unit tests + the end-to-end run against the fake drumsd
.venv-factory/bin/python -m pytest tests/test_factory.py    # the factory: deterministic builds, task shape, checkers
```

- `tests/test_e2e_fake.py` starts `tests/fake_drumsd.py` and the mock policy and runs `vf-run` through them: single
  envs, fork groups, invalid children that are dropped, a mid-episode environment failure, the reuse guard, quarantine.
  It is skipped when `vf-run` is not on the path (install the package first).
- `tests/test_factory.py` needs the generator pins; it skips itself when `openpyxl`, `docx` or `pptx` are missing
  (so the main CI job, which installs only `.[test]`, skips it; the "task factory and checkers" job runs it and the
  task-library tests in `.venv-factory`, with `DRUMS_REQUIRE_FACTORY=1` so a missing dependency fails).
  It never needs a desktop: the checkers run on files written the way the scripted solutions write them.
- Nothing in `tests/` talks to a real drumsd. Validation on a real host is the step below.

## Add a task family

Read [docs/task-library.md](docs/task-library.md) first: the rubric a family must meet to be worth training on
(verifiable end state, no shortcut, a learnable band, lossless params, a horizon tier, a named skill), what each check
kind does and does not verify, and the audit of the existing families.

A family is one generator function in a module under `src/drums_tasks/families/`, registered in that module's
`FAMILIES` dict as `name: (function, count)`. The function takes `(rng, index)` and returns a `Spec`
(`src/drums_tasks/core.py`). Everything it does must come from `rng` (from `rng_for(seed, family, index)`), so the
same seed rebuilds the same task.

A `Spec` carries:

- `files`: the desktop files the setup seeds (absolute path under `/home/user` to bytes). Office files go through
  `office_write`, which fixes zip timestamps and document properties.
- `instruction`, `app`, `open_cmd`: what the agent reads and what is open when the episode starts.
- `check`: the options for `drums_t6.check` (`kind` plus what that kind needs). Existing kinds: `text_file`,
  `files_state`, `zip_members`, `xlsx_cells`, `xlsx_table`, `xlsx_sheetnames`, `csv_table`, `docx_paragraphs`,
  `docx_bold`, `pdf_text`, `pptx_titles`, `image`, `chrome_tabs`, `chrome_bookmarks`, `json_keys`, `python_tests`,
  `sqlite_rows`, and `all` (several sub-checks that must all pass). Add a kind to `src/drums_tasks/verifier/drums_t6.py`
  only if none fits; a new kind needs a `check_alt` twin (the redundant checker, which must read the file another way).
- `oracle`: the scripted actions that solve the task. It must score 1.0.
- `near_misses`: at least two named action lists that look like solutions and must score 0.0 (wrong value, wrong file,
  wrong sheet, partial edit, ...). They are the proof that the checker cannot be gamed.
- `allow`, `roots`, `protected`: the scope manifest. The builder adds a decoy file the instruction never mentions; the
  scope probe (oracle plus one edit of that file) must be flagged by the reward audit.

Then:

1. `python -m drums_tasks.build --seed 20261108 --out /tmp/ts --check --families <name>`: builds twice in memory and
   fails on any byte difference. Fix non-determinism before anything else.
2. `.venv-factory/bin/python -m pytest tests/test_factory.py`: the checker separates the oracle from the near misses
   on the files the solutions write.
3. On a drumsd host (see `t6/host_pipeline.sh` for the full sequence):
   `python -m drums_tasks.validate --tasks /tmp/ts --out runs/<name> --only <name>` (token from `$DRUMS_TOKEN`, or
   `--token-file`).
   For every task it creates an env, forks it into no-op, oracle, near misses and scope probe, runs each, and verifies.
   A task is accepted only if the oracle scores 1.0 with a trusted audit, every near miss and the no-op score 0.0,
   and the scope probe is flagged. Put `summary.json` and `records.jsonl` from that run in the PR.
4. Bump `GENERATOR_VERSION` in `src/drums_tasks/__init__.py` whenever a build's bytes change (new family, changed
   family, changed pins). Published task sets are named by seed and generator version.

A family meant for a train / held-out study must draw every parameter, file name, content and number from `rng`, and
its `params` must name the variant fully (paths, pattern, target, expected value): `python -m drums_tasks.split`
builds the two sets from two seeds and rejects the split when a held-out variant repeats a training variant's
instruction, a seeded file (path and content) or its params. `tests/test_d1.py` shows the offline proof such a family
gets: distinct variants across indices, the oracle and every near miss scored on the files the solutions write (the
LibreOffice conversion replaced by a copy, plus a sample through a real `soffice` when one is installed), and a
byte-identical double build.

## Pull requests

- One change per PR, with the tests that cover it. A new family or checker kind comes with its validation run.
- Do not move the pins without saying why: `verifiers` is pinned to the commit prime-rl pins, the factory to drumsd's
  checker venv, and the SDK floor is the oldest version with the APIs this package calls.
- Rewards that cannot be trusted never reach the trainer as rewards (README, "Rewards that cannot be trusted"). Any
  change to `taskset.py` that touches gates, verdicts or `dropped` reasons needs a test in `tests/test_e2e_fake.py`.
- Write plain commit messages that say what changed and why. No generated attribution lines.
- Sign off every commit (`git commit -s`). The sign-off is your statement under the
  [Developer Certificate of Origin](https://developercertificate.org/) that you have the right to submit the change
  under this repository's licence (Apache-2.0).
- No secrets, tokens, hostnames of private machines, or customer names in code, tests, fixtures or logs.
- Run `ruff check .` and `python -m pytest tests` before you push; CI (`.github/workflows/ci.yml`) runs the same two
  commands on Python 3.11 and 3.12 and must be green before a merge.
- Changes to the lab verifier `src/drums_tasks/verifier/drums_t6.py` change the bytes of every build (it is copied
  into the task set and hashed in `index.json`): bump `GENERATOR_VERSION` and say so.
