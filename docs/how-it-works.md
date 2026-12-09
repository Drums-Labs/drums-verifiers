# How it works

```mermaid
flowchart LR
    T[prime-rl orchestrator] -->|episode| E[DrumsEnv]
    E -->|create / fork / close| D[drumsd]
    D --> X[(desktop)]
    E -->|task + first screenshot| A[agent: drums-chat harness]
    A -->|computer_* tool call| S[tool server]
    S -->|step| D
    D -->|screenshot| S --> A
    A -->|final reply| R[DrumsTask.task_success]
    R -->|verify| D
    D -->|score + verdict + audit| R
    R -->|valid: reward = score| T
    R -->|invalid: trace dropped, no reward| T
```

1. `DrumsEnv.run` creates the environment with the task (drumsd runs the task's own setup), waits until every gate of
   the episode has passed, and opens the conversation with the instruction and the first screenshot. With `fork_n`,
   it plays `prefix` on the parent, lets the desktop settle, forks N children and runs one agent per child.
2. The agent acts through MCP tools (`tools.py`). Each tool is one action in the desktop, a pause, and a screenshot.
   Three tool styles: `drums` (one tool per action, pixel coordinates), `scalecua` (the ScaleCUA agent's single
   `computer` tool and prompt, for ScaleCUA checkpoints) and `hybrid` (the GUI tools plus shell, file and app tools on
   the same desktop).
   Before every model call the drums-chat harness picks which screenshots of the history are sent: by default the
   newest 5 (`env.agent.harness.images_to_keep`). For throughput, `screenshots_full` / `screenshots_total` /
   `downscale` send the newest few at full size and a few older ones downscaled, and `screenshots_stride` moves that
   window in steps, so most requests extend the previous one byte for byte and the inference server's prefix cache
   hits (`src/drums_chat/window.py`; see `docs/train-on-your-gpus.md`).
3. `DrumsTask.task_success` calls `env.verify()`: drumsd runs the task's checker outside the desktop and returns the
   score, the gate verdict and the reward audit. The environment is closed after scoring, and fork states are deleted.

## Verifier contract

The reward never reaches the trainer without its verdict:

| What happened | Trace | prime-rl |
|---|---|---|
| Every gate passed, the checker ran | `reward = score` (0 or 1) | trained |
| A gate failed (isolation, mounts, network, cgroup limits, state hash, processes alive after restore), at the start or mid-episode (drumsd quarantines the environment) | no reward; `dropped = "drums_invalid:<verdict>:<gates>"` | skipped by `iter_trainable_traces`, left out of eval means |
| The checker failed, or drumsd or the desktop failed mid-episode | error (`ok = False`) | skipped |

Every scored trace carries `trace.info["drums"]`: environment and fork parent, verdict and failed gates, score,
checker error, action counts, and the reward audit drumsd attached:

- `trusted` is `True` only for a valid episode with a score and no audit flag. An older drumsd sends no audit, so
  `trusted` is `None` (unknown), never `True` by default. The metric `drums_reward_trusted` is recorded when it is known.
- `audit_flags` name what went wrong: `nondeterministic` (the same checker gave another answer on a recheck),
  `redundant_disagree` (the task's independent second checker disagreed), `scope_violation` (a file outside the
  task's allowed globs changed), `checker_crash`, `checker_timeout`, `scope_unchecked`.
- Redundant checkers: every factory task names a second checker (`check_alt`) that reads the same state through a
  different route and parser (the desktop's own tools instead of the file API; raw OOXML instead of openpyxl,
  python-docx and python-pptx; PyMuPDF instead of pypdf). drumsd runs both and compares them.

The audit never changes `score` or `valid`; this package drops invalid episodes and leaves the use of `trusted` and
the flags to the trainer. `DRUMS_RECORD=path.jsonl` writes one line per scored trace (environment, parent, verdict,
failed gates, score, reward handed out, audit flags, `trusted`, drop reason, timings) for offline audit, plus the
episode's action transcript (`transcript`: tool, arguments cut to 200 characters, status, latency) and per-turn token
counts (`turn_tokens`); `env.transcript = false` turns those two off.
