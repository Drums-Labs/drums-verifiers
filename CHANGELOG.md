# Changelog

## Unreleased

- **An env image defect is named in the dropped trace.** When drumsd's verify lists `env_defects` (a known defect of
  the desktop image, e.g. Settings segfaulting at launch), the trace is dropped as before, with the reason
  `drums_invalid:<verdict>:env_defect:<process>` and `info["env_defects"]`, never scored against the policy.

- **An app the agent crashed is a reward of 0, not a dropped trace.** drumsd's verify says `invalid_by: "agent"` when
  an app crashed in the episode's own tree during the agent's turns. The taskset then scores the trace 0
  (`rule_failed: "app crashed"`, metric `drums_app_crashed`) instead of dropping it, so a policy cannot escape a bad
  reward by crashing an app. A host-caused invalid episode is dropped as before; an older drumsd never says "agent".
- **Task factory: expect_only scopes from measured sets.**
  - `drums_tasks.scope_measure` measures each family's runtime churn on a live host: do-nothing and oracle children
    with the scope listing every change.
  - `build --rules '{"scope": "expect_only"}'` writes `expected` (the family's `allow`) and `ignore` (the measured
    churn in `src/drums_tasks/scope_sets.json`).
  - The build refuses a family that was not measured, or whose measurement was truncated. The bundled file is empty
    until the first measurement is reviewed (`docs/task-factory.md`).

- **The sanity ladder: the gate for next-screen image scorers.** `drums_image_verifiers.ladder.gate` takes a scorer's
  per-unit results on the ladder. The truth must pass every decidable unit. Every must-fail rung must pass none, in
  every slice. The must-fail rungs are the input screen, the change pasted back, and typed text or a dialog title with
  its glyphs rotated. Units the scorer cannot decide are counted and never passed. JPEG and VAE round-trips are
  reported, not gated. The fixture holds `ui_state` v3's results on the fresh ladder (seed 7, 741 units).
  **`ui_state` v3 fails the gate**: typed-text and title swaps pass 7.8% to 55.8%. A new image scorer becomes a
  `ui_state` version only after it passes this gate.
- **Three near misses at least in the hard families.** `hard_contacts_merge`, `hard_log_triage` and
  `hard_report_assemble` could give a variant only two broken solutions (when the data made the others identical to the
  answer). A variant with fewer than three now gets more, built without randomness: a missing header, a person left
  out or a changed CRM export (contacts); the slowest id missing or wrong, or a count off by one (logs); the first
  paragraph left out (report). Tasks, oracles and every list that already had three are unchanged.
  `GENERATOR_VERSION` is `t6-factory-5`.
- **`ui_state` v3 is the default.** It is the experiment's scorer at 03331935, copied unchanged. When the true next
  screen does not change (no change region), it passes an output that leaves the whole screen alone; v2 failed every
  output there. Elsewhere v3 scores as v2. **The experiment calls this scorer "scorer-v2"; here it is v3.** Every
  result now carries `ui_state_version`, `scorer`, `experiment_scorer` and `scorer_commit`:
  v1 = `scorer-v1` / experiment `scorer-v1` / 536a29d0; v2 = `scorer-v2` / experiment `scorer-v1` / 4b3c0313;
  v3 = `ui_state-v3` / experiment `scorer-v2` / 03331935. `version=1` and `version=2` still reproduce older scores.
- **`ui_state` v2 is the default.** It is the experiment's scorer at 4b3c0313, copied unchanged: for a checkbox or radio
  action whose control box the true change does not touch, it scores the whole change region instead of the box alone.
  `version=1` keeps the old scorer so earlier scores can be reproduced. Each result says `scorer` and `scorer_commit`.
- **Image verifiers (`drums_image_verifiers`, extra `images`).** Deterministic checks for image edit and generation
  tasks, with the desktop checkers' return shape, `{"score": 0 | 1, "info": {...}}`:
  - `ui_state`: the next-screen check of the ideogram-gui-edit experiment (scorer-v1), copied unchanged;
  - `masked_preservation`: no change outside the edit boxes (collateral blobs, optional masked SSIM);
  - `ocr_region`: the text in a box (contains, exact or token F1); a target that does not read is refused, not passed;
  - `palette`: each brand hex colour covers a share of a box.
  `load_custom` loads a client's `verify(input, output, expected, **opts)`, and `ready_check` is the gate before a task
  is ready: the target passes, the unchanged input fails, a second call agrees.
- **Runs on your own compute send the run monitor's records.** With `[drums] training_run_id` and `console_api`,
  `train` posts `POST <console_api>/training-runs/<id>/monitor/records` once a minute and when it ends, as the Drums
  GPUs launcher does. It sends:
  - each scored attempt of `drums-record.jsonl` as a `train` episode (this recipe has no online validation), with the newest step prime-rl had logged as its `policy_step`, and every field within the contract's limits;
  - one row per trained step with its mean reward.
  Held-out tasks are never sent. The records go in batches of 200 and are never sent twice (`<run dir>/monitor-sent.json`). A 404 turns sending off and a 400 is logged once; a failure never stops training. It is off for the managed recipe, whose launcher sends those records, and with `DRUMS_MONITOR_RECORDS=off`.
- **A LoRA export also writes the merged model.** `drums_rl.py export` with `[run] adapter = "lora"` writes the PEFT
  adapter to `exports/<run>/step_N/adapter/` and the adapter merged into the base (`templates/common/drums_lora_merge.py`,
  W += B·A·alpha/r in float32, stored in the base dtype, shard by shard) to `exports/<run>/step_N/`. Evaluating or
  serving an export therefore works the same for LoRA and full runs. The merged copy is as large as the base model.
  The merge refuses an adapter module with no matching base weight and writes nothing. It matches PEFT's
  `merge_and_unload` on a tiny Qwen3 (test needs torch, transformers and peft; skipped without them). Full-weight
  exports are unchanged. Before this, the adapter sat at `exports/<run>/step_N/` itself.
- **The shape adapter reads a string pair in x.** `adapt_args` rewrites `{"x": "717, 683"}` (or `"(717, 683)"`) to
  x and y for click, move and scroll, when `y` is absent or equals the second number (reason `x_string_pair`). A `y`
  that disagrees is left alone for the tool to refuse; nothing is guessed. This applies to every model, including the
  Qwen3.5 27B path. Training picks it up when a trainer image pins this version (images pin a drums-verifiers commit
  and never change silently); the Drums eval worker carries the same rule. In 50 click probes at
  temperature 0.8, Qwen3.5 4B wrote this shape 45 times and Qwen3.5 9B 6 times.
- **Task rules: `require_done` and a blocked terminal.** A task can carry `drums_rules` = `{"require_done": bool,
  "terminal": "allowed" | "blocked"}` in its OSWorld JSON (`drums_verifiers/rules.py`); the Drums eval worker applies
  the same rules to the same task. Absent, nothing changes. Models can keep acting after the task is done when only the
  end state is scored: with `require_done` the agent gets a `computer_done` tool, calling it ends the rollout before
  the next model call (tool calls after it do nothing), and the reward is 1 only when it was called (a valid 0
  otherwise, also at the turn cap). With `terminal = "blocked"` the key tool refuses ctrl+alt+t, super+t and alt+f2 (and
  the hybrid style its shell tool) as invalid actions, a setup step removes the terminal shortcuts and launchers and
  installs a detector hook, and a detector run before the verifier makes any terminal use a valid 0 ("terminal used").
  `trace.info["drums"]` and the record row carry `rules`, `done_called`, `terminal_used` and `rule_failed`. The factory
  writes rules into every task with `generate(..., rules=...)` / `build --rules '{...}'`.
- **A stopped trainer closes its desktops.** The env workers write every desktop they open and close to
  `<run>/drums-desktops.jsonl` (`$DRUMS_DESKTOPS_FILE`). The train command deletes the desktops still open whenever it
  stops: a clean end, a stop signal, a crash, or SIGTERM or SIGINT. `modal app stop` and preemptions now reach the train
  command as SIGTERM, where the Modal function used to SIGKILL it. On a signal, prime-rl gets 8 s, the desktops are
  closed, and the trainer run stays open for a retry. A new attempt first closes what an earlier one left. For a
  SIGKILL, the trainer run is opened with `release_after_s` (`[run] release_after_s`, default 120). The gateway can then
  close the desktops of a trainer it has not heard from, and a small heartbeat goes every `release_after_s / 6`. A
  retry whose trainer run was marked lost opens a new trainer run for the same console run. Before this, the
  desktops of a hard-stopped attempt stayed leased until they were deleted by hand.
- **`[run] batch_size` and `[run] max_turns` in rl-config.toml.** The samples per step were fixed at 128 in
  `drums_rl.py`, and the turn limit lived only in the recipe (`env.agent.max_turns`), so the Drums console's run form
  (which can only say 15) and the trainer could disagree: a run could show 15 on the run page while its recipe
  ran 30. Now `batch_size` (default 128) sets the orchestrator batch, and `max_turns` (default 0: the recipe's own,
  1 to 100) rewrites every `env.agent.max_turns` line of the recipe for training and for evaluation.
- **GUI clicks from base Qwen3.5 are no longer all refused.** Qwen3.5 27B (served by vLLM with the `qwen3_coder` tool
  parser) answers a screenshot with `computer_click {"x": [125, 965], "clicks": 2}`: the point as a pair in `x`, on
  Qwen's native 0..1000 grid. The tools take integer pixels `x` and `y`, so every such call failed validation and the
  GUI families scored 0%. Now:
  - `env.taskset.task.tools.coordinates = "relative_1000"` (`drums` and `hybrid` styles; default `"pixels"`, unchanged):
    click, move, drag and scroll take points on a 0..1000 grid over the screenshot, mapped straight to the screen
    (`min(sw - 1, round(x * sw / 1000))`). A point off the grid is refused with
    `Invalid action: coordinate (X, Y) is outside the 0..1000 grid`. The system prompt's coordinates line and the
    click and move descriptions say so. In pixels mode the prompt and the tool schema are byte for byte unchanged.
  - A shape adapter (`drums_verifiers/coords.py`) in the drums-chat program rewrites each GUI call before the program
    stores and dispatches it: an `x` pair (`x_pair`), a `coordinate`/`coordinates` pair (`coordinate_key`), drag
    pairs, and fractional floats (`rounded`). The rewritten call replaces the original in the history. The reasons go
    to the program's stderr and to the call's transcript entry (`adapted`). A call that needs no change is untouched.
  - The coordinate space is logged once per process and recorded in every record row (`coordinates`).
  - The training recipe sets `relative_1000` for its Qwen3.5 model, and evaluation inherits it. A recipe with this key
    needs this drums-verifiers.
- **A scan's and an evaluation's desktops count toward the run.** Before this, the desktops of
  `modal run app.py::evaluate` (the step-0 scan and a base pilot) carried no label, so the console attributed them to
  no run. The console counts a run's desktops by the labels of its trainer runs. Now every command of a console run
  uses one label, `run-<first 8 of the console run id>` (or `[drums] run_label`):
  - `train` opens its gateway run with that label;
  - `scan` and `evaluate` put it on their desktops (`X-Drums-Run-Label`, through the environment of prime-rl's env
    workers). They open no gateway run.

  Only desktops from the gateway the run reports to are labelled; without a training run nothing changes.

- **The trainer stops when Drums ends the run.** When a console run reached its USD cap, Drums
  cancelled it and refused new desktops with 403 `budget_exceeded`. The trainer then retried refused episodes
  for almost two hours and logged the failures only as WARNING. Now:
  - `DrumsEnv` stops asking for desktops at the first create refused with `budget_exceeded`,
    `workspace_budget_exceeded`, `credits_required` (any 402), `run_cancelled` or `run_stopped`. It also stops after
    `refused_creates_max` (8) creates in a row refused with any other 4xx. It logs the refusal at ERROR and writes it
    to `$DRUMS_STOP_FILE`. Record rows carry `refused: {status, code}`.
  - `drums_rl.py train` watches for these signals:
    - the stop file;
    - the record, which also catches images older than this change;
    - the console run's status (`GET .../training-runs/<id>/status`, or the run itself on an older console);
    - a gateway heartbeat refused because the run ended.

    At the first signal it waits for a checkpoint being written, stops prime-rl, and logs at ERROR. It then closes the
    trainer run with the reason and exits normally, so Modal does not retry and the GPUs are released. A retry or a
    launch of a run whose console run has ended does not start.
  - New keys: `[drums] refused_creates_max`, `[run] stop_grace_s`, `stop_watch_s`, `console_poll_s`.

- **A create the gateway refused before starting anything is asked again.** When the gateway's control-plane database
  does not answer, `POST /v1/slots` gets 503 with `details.started: false` ("no desktop was started; safe to retry").
  `DrumsEnv` now waits and asks again, for up to the new `unavailable_wait_s` (120 s by default):
  - the backoff is 2 s doubling to 30 s, and never shorter than the reply's Retry-After;
  - each wait is recorded in `admission_waits` with reason `unavailable`.

  A 503 that may have started a desktop, or a create with no reply at all, still fails the episode as before.

- **The budget counts what Modal bills.** The meter undercounted what Modal billed, for two reasons:
  the rates had changed since the config was written, and Modal bills memory as the larger of the request and the
  use, which can be well above the request. The fix:
  - `launch` reads Modal's current rates and they override `[prices]`. The config's prices are now 4.99 (H200) and
    7.49 (B200).
  - The meter charges memory as Modal does, from the container's own use, or the request times the new
    `[prices] memory_margin` (3) where use cannot be read.
  - Ledger rows carry their accrued cost; rows from older versions are still counted as before.
  - Two meters started in the same second no longer overwrite each other's ledger row.

- **The console shows prime-rl's own numbers per step.** The reporter reads prime-rl's file monitor
  (`<run>/monitors/file/metrics.jsonl`) and sends each step once, with:
  - `reward_mean`: the mean over every episode scored for that step (`train/agg/all`);
  - `zero_advantage_share`: `rollout/no_signal` over `rollout/attempts`;
  - `rollouts`: the step's attempts.

  The newest step also becomes the run's last reward and zero-advantage share. A checkpoint's `reward_mean` is now
  its own step's figure. Before this, both were the mean of the newest 256 traces, which mixes steps.
  Before the first step, or without the monitor file, the reporter behaves as before. prime-rl's step line prints
  the trained batch's mean, which counts only groups with a reward signal and so sits near 0.5; it stays in the
  log only.
- **A reported run's desktops carry the run.** Once `train` has opened its gateway run, it puts `DRUMS_RUN_ID` and
  `DRUMS_RUN_LABEL` in the environment prime-rl's env workers inherit, and `drums_verifiers.sdk` sends them as
  `X-Drums-Run-Id` / `X-Drums-Run-Label` on every desktop create (drums-sdk 0.3.0 and 0.4.0). The gateway then
  labels those desktops with the run, so the console run page counts them. Before this, a run's desktops were created
  without either header, and the page showed none. Only when the desktops come from the gateway the run was opened on.
- **Checkpoints reach the Drums console, and a checkpoint can be served.**
  - With `[drums] console_api`, `train` reports every complete checkpoint to the console run: its step, the mean
    reward, and `modal://<runs volume>/...` or `file://<host>/...`. Each step is reported once; a refused report is
    not retried.
  - `templates/modal/serve.py` serves the base model or an exported checkpoint as a keyed OpenAI-compatible vLLM
    endpoint, with the recipe's tool and reasoning parsers, on one H200, at most one container, scale to zero and a
    timeout.
  - `serve.py register` waits until the endpoint answers, then reports the console deployment live, or stopped.
  - `run.sh` passes `DRUMS_CONSOLE_API` / `DRUMS_CONSOLE_TOKEN` and the checkpoint location prefix to Docker.
  - Tests: `tests/test_reporter.py`, `tests/test_serving.py`.
- **The GPU templates report to the Drums console.** With `[drums] training_run_id` (written by the console into the
  run's `rl-config.toml`), `train` opens a gateway run linked to that console run (`POST /v1/runs` with an
  `Idempotency-Key`, so a retried container continues the same run), heartbeats the last complete checkpoint's step
  and the mean reward once a minute, and closes it when the command ends cleanly. `DRUMS_REPORT_URL` /
  `DRUMS_REPORT_TOKEN` override `DRUMS_URL` / `DRUMS_TOKEN`. A reporting failure is printed and never stops training.
  Modal's `download` gets the secret, so `HF_TOKEN` reaches a gated model; `run.sh` passes the report variables to
  Docker. `tests/test_reporter.py` covers it against a stand-in gateway.
- **Modal stops a train attempt after the hours budget.** The train function's timeout is `[budget] hours` plus 30
  minutes (at most 24 h; 24 h when `hours` is 0), so an attempt whose runner hangs past the budget is ended by Modal.

- **Works with drums-sdk 0.4.0.** SDK 0.4.0 retries 429 Overloaded inside the client for up to 60 s by default. On top
  of `DrumsEnv`'s own admission wait this stretched every refused create or fork by the SDK's budget, and the waits
  never reached the episode's `admission_waits`; a fresh install (which resolves 0.4.0) failed two tests. The client
  this package builds now turns the SDK's 429 retry off (`RetryPolicy(max_wait_s=0)`, the 0.3.0 behaviour), so
  admission is handled in one place, bounded by `admission_wait_s` and recorded. With 0.3.0, which has no retry
  policy, nothing changes. The dependency is `drums-sdk>=0.3.0,<0.5`; `tests/test_sdk_client.py` covers both.

## 0.3.0 - 2026-11-18

The post-D1 fixes integrated on one branch (drums-verifiers #12 to #18). Tagged `v0.3.0` and on PyPI since 2026-11-18;
the GPU templates install it by commit or by release (`[image] drums_verifiers` in `templates/rl-config.toml`).

- The GPU templates no longer install `main`: `[image] drums_verifiers` is a commit placeholder (`PIN_A_COMMIT`) that
  `run.sh build`, the Modal app and `check` refuse until it is a 40-character sha or a release (`==X.Y.Z`).
- `drums_tasks.validate` takes its token from `$DRUMS_TOKEN` by default, like the SDK and the docs (A-14).
  `--token-file` still works and wins when given; without either it falls back to `$DRUMS_TOKEN_FILE`, then
  `~/.drums-token`. New `--url` (default `$DRUMS_URL`).
- Episode transcripts (A-42): each `DRUMS_RECORD` / `record_path` row now has `transcript`, the episode's tool calls in
  order (`tool`, `args` as JSON cut to 200 characters, `status` = ok / invalid / env_failed / quarantined / skipped /
  no_action / error, `latency_s` for the whole action + pause + screenshot, `t`). It also has `turn_tokens`, the prompt
  (cache reads included), cached and completion tokens and seconds of each model call; the token fields are null when
  the client reports no usage. The action list is also in `trace.info["drums"]["transcript"]`. On by default;
  `env.transcript = false` gives the 0.2.2 rows.
- Throughput options for the drums-chat screenshot window (A-39 correction), all off by default: the default request
  is byte-identical to 0.2.2's.
  - `env.agent.harness.screenshots_full` (default: `images_to_keep`): the newest screenshots sent at full size.
  - `screenshots_total` (default: `screenshots_full`): screenshots kept at all. Those older than `screenshots_full`
    are downscaled by `downscale` (default 0.5, a width and height factor; 1 = full size).
  - `screenshots_stride` (default 1): move the window in steps of N screenshots, so on N - 1 turns of N the request
    is the previous one plus the new messages, byte for byte, and vLLM's prefix cache covers the whole history.
  - The system prompt and the first user message (task text and first screenshot) are never changed. The chat
    program declares Pillow only when it downscales. The window is its own module (`src/drums_chat/window.py`),
    embedded verbatim in the chat program.
- Train on your own GPUs: `templates/` and `docs/train-on-your-gpus.md`. One config file (`templates/rl-config.toml`:
  model, GPU type and split, Drums secret, task set, budget, prices, image pins) drives one runner
  (`templates/common/drums_rl.py`). The runner works in your own Modal account (`templates/modal/app.py`: volumes, a
  Secret, GPU fallback lists, a start deadline that cancels a launch with no container, retries that resume) or on
  any 8-GPU Linux machine (`templates/gpu-box/run.sh`, the same image under Docker).
  - Commands: download (writes `refs/main` for a pinned revision), check, scan (step-0 rates and the pool report),
    smoke, train, evaluate, export, spend.
  - `train` moves partial checkpoint directories aside before it resumes, and stops itself at the budget (a GPU-spend
    ledger across all launches).
  - The prime-rl recipe (`templates/common/prime-rl-drums.toml`) is D1's validated config (IPO loss, no reference KL)
    plus throughput settings not yet validated on GPUs.
  - `drums_rl.py pool-report` reads the expected zero-advantage share from a record file.
- A task can name its lab verifier by hash (drumsd's verifier sandbox, Drums-Labs/drumsd#27).
  - `python -m drums_tasks.build --verifier-ref hash` adds `evaluator.verifier_sha256` (and the redundant checker's) to every task. The default `name` keeps the bytes.
  - `index.json` records `verifier_sha256` and `verifier_ref`.
  - `drums_tasks.upload.ensure_verifiers` asks the host for each hash a task set names and uploads the local file when it is missing (`POST /v1/verifiers`). `drums_tasks.validate` runs it before the first create (`--verifier FILE` for your own). `DrumsEnv` runs it before a task's first create, once per host (`verifier_files` in the env config).
- The task library (`docs/task-library.md`): a rubric for what makes a computer-use task good for RL (end-state
  checker with near misses and a no-op that scores 0, a learnable band measured by a K = 2 step-0 scan, lossless
  params, horizon tiers, named skills, binary reward by default, contamination rules), what each check kind does and
  does not verify, and an audit of the 40 existing families: 21 keep, 5 fix, 3 drop, 11 park (writer_bold moves to fix: in 3 to 7 of 96 variants its phrase occurs twice and
  the oracle scores 0) (Chrome, GIMP and
  VS Code are not proven on Drums).
- 11 new families, 96 variants each, all on existing check kinds, each with an oracle, three to five near misses and
  lossless params: medium-horizon `medium_files_rules`, `medium_calc_pipeline`, `medium_writer_restructure`;
  multi-app `multi_csv_report`, `multi_letter_fill`; hidden-state `hidden_files_dotfiles`, `hidden_calc_rows`,
  `hidden_writer_readonly`; recovery (the setup creates the fault) `recover_files_interrupted`, `recover_calc_column`,
  `recover_writer_steps`. Modules `families/medium.py`, `workflow.py`, `hidden.py`, `recovery.py`, helpers in
  `lib.py`. None has run on a live desktop yet.
- `params` is lossless in the 26 pre-D1 families on the apps Drums runs today: each records every drawn parameter and
  a digest of the drawn content, so the split's three-way overlap check (instruction, file, params) passes for the
  kept families without skipping the params check. The tasks are byte-identical to 0.2.2 (pinned in
  `tests/test_library.py`); only `solutions.jsonl` changes.
- A third near miss for files_delete_pattern, calc_rename_sheet, writer_delete_para, writer_bold, writer_heading,
  impress_title, impress_delete_slide and impress_add_slide.
- `drums_tasks.split --start N`: both index ranges start at N, so a later pool of a family never reuses an earlier
  pool's task ids.
- `GENERATOR_VERSION` is `t6-factory-3`.
- `tests/test_library.py`: the new families and the kept ones offline (oracle 1, near misses 0, no-op 0 under both
  checkers; zero overlap at the default seeds; unchanged task bytes).

## 0.2.2 - 2026-11-16

- Three task families for the D1 study, one per app (`src/drums_tasks/families/d1.py`): `d1_files_collect` (copy
  every file matching a pattern from a folder tree into a target folder under a renaming scheme), `d1_calc_aggregate`
  (a sum, average, count or maximum of a column under a condition, written to a cell) and `d1_writer_style` (bold every
  occurrence of a word, save under a new name). 96 variants each at scale 1.0; four near misses each.
- `python -m drums_tasks.split`: a training set and a held-out set of one family from two seeds, `pool.json`, and an
  overlap check (instruction text, seeded file path and content, params) that fails the split on any collision.
  `drums_tasks.build.generate` takes `count` and `start` for that.
- `GENERATOR_VERSION` is `t6-factory-2`: the default build is now 40 families, 1,928 tasks, 5,437 near misses.
- `drums_tasks.validate` retries drumsd's 429 (admission) on step and verify as well, not only on create and fork.
- Factory action steps chunk file writes at 8,000 base64 characters (drumsd caps a step argument at 8,192); setup
  steps keep 60,000.
- The built wheel and sdist are no longer tracked in the repository (`dist/` is ignored).

## 0.2.1 - 2026-11-13

First release on PyPI: `pip install drums-verifiers`.

- Depends on `verifiers>=0.4.1,<0.5` from PyPI (prime-rl main requires 0.4.1 too) instead of a git-pinned commit, and
  on `drums-sdk>=0.3.0`.
- `vf-eval` was removed upstream in 0.4.1; the README, CONTRIBUTING and the end-to-end tests use `vf-run`, which takes
  the same `-m`, `-n`, `-r`, `--client.*` and `--env.*` options (there is no `--no-push`). `vf-run` exits non-zero when
  every episode errored; the tests allow that for the deliberate env-crash scenario.
- Package metadata for PyPI: readme, classifiers, keywords, project URLs (docs at docs.drums.run).
- Release workflow (`.github/workflows/release.yml`): a `v*` tag builds, tests the wheel on Python 3.11 to 3.13 and
  publishes from the `pypi` environment.

## 0.2.0 - 2026-11-11

Repository tag `v0.2.0` (the rc1 code plus the SDK 0.2.5 API); not published to PyPI.

## 0.1.0 - 2026-10-31

Repository tag `rc1`: the first internal release.
