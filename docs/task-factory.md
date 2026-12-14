# Task format and the task factory

A task is an OSWorld task JSON: `id`, `instruction`, `config` (setup steps drumsd runs before the episode) and an
`evaluator`. OSWorld's own tasks are served by id from drumsd's pinned OSWorld checkout (`task_ids`), or read from a
directory of `<id>.json` files (`tasks_dir`).

The task factory (`drums_tasks`) generates tasks in the same format with a `drums_verifier` evaluator: a function in
the lab verifier `drums_t6.py`, its options, a redundant checker, and a scope manifest (the sha256 of every seeded file
under the task's roots, plus the globs the task is allowed to change). 75 families across eight apps; the default
build is 3,920 tasks with 14,665 near-miss solutions. Which families are worth training on, and why, is in
[task-library.md](task-library.md). Everything is a function of `(seed, family, index)`:

```bash
python -m drums_tasks.build --seed 1 --out /tmp/ts --check
```

writes `tasks.jsonl` (what an environment is created with; no solutions inside), `solutions.jsonl` (the scripted
oracle, the near misses and the scope probe of every task), `drums_t6.py` (drumsd 0.2.2 ships it; on an older host
install it as root into `/etc/drums/verifiers/`) and `index.json` (counts, the sha256 of each file, and
`verifier_sha256`). `--check` builds twice and fails on any byte difference.

`--verifier-ref hash` also names the verifier by its sha256 in every task (`evaluator.verifier_sha256`). drumsd then
runs it in its verifier sandbox (no network, no host files, an unprivileged uid, CPU, memory and wall budgets) and
refuses to create an env whose verifier hash it does not have (422 `verifier_missing`). `drums_tasks.validate` and
`DrumsEnv` upload a missing verifier before the first create: the bundled `drums_t6` always, your own with
`--verifier FILE` (validate) or `verifier_files` (DrumsEnv config). The default `--verifier-ref name` writes the same
bytes as before.

The check kinds `drums_t6` (VERSION 1) has, which is what a template can ask for. A kind that is not listed
needs a new verifier version, which means new bytes and a new hash:

| kind | checks |
|---|---|
| `text_file` | a text file's content (modes `exact_strip`, `lines`, `lines_set`, `number`, `contains_all`) |
| `files_state` | files exist with a sha256, are absent, directories exist, a directory's exact listing |
| `zip_members` | an archive's member names and contents |
| `xlsx_cells`, `xlsx_table`, `xlsx_sheetnames` | cells (numbers within `tol`), a table, sheet names |
| `csv_table` | a CSV's rows |
| `docx_paragraphs`, `docx_bold` | paragraph text; bold runs. This is the only character-style check: italic and highlight are not checkable yet |
| `pdf_text` | a PDF's text |
| `pptx_titles` | slide titles |
| `image` | an image matches an expected one (size, pixels, format) |
| `chrome_tabs`, `chrome_bookmarks` | open tabs, bookmarks |
| `json_keys` | keys of a JSON (or JSONC) settings file |
| `python_tests` | a test script passes in the desktop |
| `sqlite_rows` | rows of a SQLite query |
| `all` | every sub-check passes (multi-step and multi-app tasks) |

The CAD families use a second verifier module, `drums_cad.py` (kinds `fcstd`, `step`, `all`; see
[task-library.md](task-library.md#5-cad-parts-freecad-9-families)). A build that has CAD tasks writes it next to
`drums_t6.py` and records its sha256 in `index.json`. Install it on the host the same way, as root, into
`/etc/drums/verifiers/drums_cad.py`, or let `validate` upload it when the tasks name it by hash.

Only `tasks.jsonl` and the verifier go to a host; the solutions are for the validator
(`python -m drums_tasks.validate`), which forks every task into no-op, oracle, near misses and scope probe on a live
host and accepts a task only when the checker separates them. The generator is deterministic, so anyone with the code
and a seed can rebuild a task set and its solutions; treat the seed of an evaluation set accordingly.

## Every side effect: `--rules '{"scope": "expect_only"}'`

The default scope checks the task's own folders. With the task rule `scope: "expect_only"` (drumsd's reward audit,
`docs/reward-audit.md` there), a task's audit lists every change under the home folder since its setup, app state
included, and any change outside the task's expected set fails the attempt. A build with that rule writes each task's
scope as:

- **`expected`:** the family's `allow`, exactly what the task may change;
- **`ignore`:** the family's measured runtime churn, from `src/drums_tasks/scope_sets.json`. That is what the
  desktop's apps rewrite on their own: file manager tags, recent files, settings caches.

**Measuring the churn.** It is measured on a live host, never guessed:

```bash
python -m drums_tasks.build --seed 1 --out /tmp/ts
python -m drums_tasks.scope_measure --tasks /tmp/ts --out runs/scope --per-family 3 --repeats 2
```

`scope_measure` creates each sampled task with its scope switched to list every change. It forks the task into
do-nothing and oracle children and reads what each changed:
- **Ignored:** paths a do-nothing child changed, and paths the oracle changed outside `allow` in at least two tasks.
- **Unexplained:** a path seen in one task only. It is listed for a person to read, never ignored.

Review `runs/scope/scope_sets.json`, then copy the families you accept into `src/drums_tasks/scope_sets.json`.

**What the build refuses.** A family with no measured set, or whose measurement was truncated (a child changed more
paths than the audit lists), is refused in expect_only mode.

**Host requirements.** The host needs drumsd with expect_only, including a fork child keeping its parent's start state
(Drums-Labs/drumsd#57 and #58).

How to add a family: [CONTRIBUTING.md](../CONTRIBUTING.md#add-a-task-family).

For a study that trains on some variants of one family and measures on others, `drums_tasks.split` builds a training
set and a held-out set of that family from two seeds and writes `pool.json` beside them (ids, params, both seeds, the
sha256 of each set); it fails when any held-out variant shares its instruction, a seeded file or its params with a
training variant:

```bash
python -m drums_tasks.split --family d1_calc_aggregate --train-seed A --heldout-seed B --train 64 --heldout 32 --out /tmp/pool
```

For a project with a validation set, give several families and a third seed. The counts are totals, spread over the
families; a validation variant may not overlap a training one, and a held-out variant neither:

```bash
python -m drums_tasks.split --family bom_edit_qty,bom_sort,bom_markup --train-seed A --validation-seed B \
    --heldout-seed C --train 40 --validation 10 --heldout 20 --out /tmp/pool
```
