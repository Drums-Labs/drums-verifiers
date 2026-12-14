"""Drums computer-use tasks as a verifiers v1 taskset + env.

One rollout = one Drums env (an isolated desktop from drumsd) running one OSWorld task:
  DrumsEnv.run          creates the env with the task (drumsd runs the task's own setup), waits for the episode's gates,
                        and opens the conversation with the instruction and the first screenshot
  the agent             any harness with MCP tools (default: verifiers' `null` chat loop); the actions are the
                        `computer_*` tools (tools.py), each answered with a screenshot
  DrumsTask reward      env.verify(): OSWorld's own checker, run by drumsd, together with the episode's gate verdict
  the env is closed after scoring.

Invalid episodes never reach the trainer as a normal reward, with one exception (below):
  - drumsd's verdict is not "valid" (a gate failed: isolation, mounts, network, cgroup limits, state hash, processes alive after
    the restore)  -> no reward is recorded and the trace is DROPPED (`trace.dropped = "drums_invalid:<gates>"`); prime-rl's
    algorithms skip dropped traces (iter_trainable_traces) and eval leaves them out of reward means.
  - the checker could not run, or the env failed mid-episode (tools.py infra_error) -> the reward raises, the trace ends as an
    ERROR (`trace.ok = False`); prime-rl skips errored traces too.
  The flagged score is kept in `trace.info["drums"]` for audit.
  The exception: an app the agent's own input crashed (drumsd's `invalid_by: "agent"`, an app crash in the episode's
  tree during its turns) is the agent's failure: reward 0, never dropped. An agent must not escape a bad reward by
  crashing the file manager (`info["rule_failed"] = "app crashed"`, metric `drums_app_crashed`).

Group rollouts from one reached state (GRPO from a fork): with `fork_n = N`, one episode creates the parent env, plays the
`prefix` actions, lets the desktop settle, forks N children with env.fork(N) and runs one agent per child; each child is
scored by its own checker and verdict. The N traces of the episode are the group: prime-rl's `grpo` with `group_size = 1`
(the group is the one episode) or `hierarchical_grpo` with `episode_agents = ["agent"]`.

Task rules (rules.py): a task's `drums_rules` can require an explicit `computer_done` (the reward is 1 only when it was
called) and block the terminal (refused shortcuts, a setup step, and a detector before the verifier: terminal use is a
valid 0). Absent, nothing changes.

Every scored trace is also appended to a JSONL record (`record_path`): env ids, fork parent, verdict, failed gates, score,
reward handed out, drop reason, timings. With `transcript = true` (the default) the row also carries the episode's action
list (`transcript`: tool, arguments cut to 200 characters, status, latency) and per-turn token counts (`turn_tokens`: prompt,
cached and completion tokens of each model call, when the client reports usage); the action list is in
`trace.info["drums"]["transcript"]` too.

Stop signals: a desktop create or fork refused for good (403 `budget_exceeded` or `workspace_budget_exceeded`, 402
`credits_required`, a run that was cancelled or stopped), or `refused_creates_max` creates in a row refused with any
other 4xx, stops this process from asking for desktops: the refusal is logged at ERROR, written to $DRUMS_STOP_FILE
(drums_rl.py's train command watches it and ends the run), and every later episode fails at once without calling the
gateway. Waiting does not lift such a limit, so retrying only keeps the GPUs busy for nothing.

Desktops held: with $DRUMS_DESKTOPS_FILE set (drums_rl.py's train command sets it), every env this process creates is
appended to that file as `{"op": "open", "id": ...}` and every env it closes as `{"op": "close", "id": ...}`. When the
trainer stops, cleanly or on SIGTERM, it deletes what is still open, so a stopped trainer does not leave desktops
running until their idle lease ends."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import uuid
from collections.abc import Iterator

from pydantic import Field

import verifiers.v1 as vf

from .episodes import FrameRecorder
from . import actions as A
from . import rules as R
from . import scalecua as S
from . import sdk
from .tools import ComputerConfig, ComputerToolset, DrumsState, HybridToolset, ScaleCuaToolset
from drums_tasks.upload import ensure_verifiers, sources_from_files, task_hashes

SYSTEM_PROMPT = """You control an Ubuntu desktop through tools. Each tool performs one action and returns a screenshot.
Coordinates are pixels of the screenshot you see ({w}x{h}); (0, 0) is the top-left corner.
Tools: computer_click, computer_move, computer_drag, computer_scroll, computer_type_text, computer_key, computer_wait,
computer_screenshot. When the task is complete, reply with a short message and no tool call."""

HYBRID_PROMPT = """You control an Ubuntu desktop through tools: GUI tools (computer_click, computer_move, computer_drag,
computer_scroll, computer_type_text, computer_key, computer_wait, computer_screenshot; coordinates are pixels of the
{w}x{h} screenshot) and tools that act on the same desktop without the GUI (computer_shell, computer_read_file,
computer_write_file, computer_list_dir, computer_office_convert, computer_spreadsheet_read, computer_browser_tabs,
computer_browser_open). Files are shared: a file the browser downloads is in ~/Downloads for the shell at once.
When the task is complete, reply with a short message and no tool call."""

PIXELS_LINE = "Coordinates are pixels of the screenshot you see ({w}x{h}); (0, 0) is the top-left corner."
GRID_LINE = ("Coordinates are on a 0-1000 grid over the screenshot you see: (0, 0) is the top-left corner and (1000, 1000) "
             "the bottom-right.")
HYBRID_PIXELS = "coordinates are pixels of the\n{w}x{h} screenshot"
HYBRID_GRID = "coordinates are on a 0-1000 grid over the\nscreenshot, (0, 0) top-left and (1000, 1000) bottom-right"


def system_prompt(style: str, obs: tuple[int, int], coordinates: str = "pixels", rules: R.Rules | None = None) -> str:
    """The system prompt of a tool style. relative_1000 (drums, hybrid) replaces the pixel coordinates sentence. A task
    whose rules require done gets rules.DONE_SENTENCE in place of the closing sentence (the scalecua style keeps its own
    prompt: its DONE action counts as done)."""
    if style == "scalecua":
        return S.build_system_prompt()
    if style == "hybrid":
        p = HYBRID_PROMPT if coordinates == "pixels" else HYBRID_PROMPT.replace(HYBRID_PIXELS, HYBRID_GRID)
    else:
        p = SYSTEM_PROMPT if coordinates == "pixels" else SYSTEM_PROMPT.replace(PIXELS_LINE, GRID_LINE)
    p = p.format(w=obs[0], h=obs[1])
    return R.system_prompt_with_done(p) if rules and rules.require_done else p


class DrumsTaskData(vf.TaskData):
    osworld: dict
    """The OSWorld task JSON (id, instruction, config, evaluator), as drumsd serves it from its pinned OSWorld checkout."""
    drums_image: str = "osworld-ubuntu"
    drums_env_id: str | None = None
    """Set by DrumsEnv on the copy of the task each agent runs (the rollout's env); never set in the taskset."""
    drums_episode: int | None = None
    drums_steps: int | None = None
    """The env's lifetime step count when DrumsEnv handed it to the agent (the reuse guard compares it)."""
    drums_parent: str | None = None
    drums_turn_cap: int | None = None
    """The agent's max_turns, copied by DrumsEnv: the response that would be the last allowed turn may not run actions."""
    drums_transcript: bool = True
    """Copied from DrumsEnvConfig.transcript: the tool server records each tool call when True."""
    drums_frames: str | None = None
    """Set by DrumsEnv on a rollout sampled for episode videos (episodes.py): the directory the tool server writes the
    rollout's frames under. None: nothing is recorded."""


class DrumsTaskConfig(vf.TaskConfig):
    tools: ComputerConfig = ComputerConfig()
    verify_timeout_s: float = 600.0


def step_count(env) -> int:
    """Lifetime number of steps drumsd ran on this env (its per-op metrics)."""
    return int((((env.metrics().get("usage") or {}).get("ops") or {}).get("step") or {}).get("n") or 0)


class DrumsTask(vf.Task[DrumsTaskData, DrumsState, DrumsTaskConfig]):
    @property
    def key(self) -> str:
        return f"osworld:{self.data.osworld.get('id')}"

    @classmethod
    def toolsets(cls, config: DrumsTaskConfig) -> list[vf.Toolset]:
        cls_ = {"scalecua": ScaleCuaToolset, "hybrid": HybridToolset}.get(config.tools.style, ComputerToolset)
        return [cls_(config.tools)]

    async def setup(self, trace: vf.Trace) -> None:
        """Refuse to start an agent on an env that is not exactly the one DrumsEnv prepared: same env, same episode, ready.
        (An agent-level retry would otherwise continue on a desktop a failed attempt already changed.)"""
        if not self.data.drums_env_id:
            raise RuntimeError("no Drums env: run this taskset with its DrumsEnv (the package's exported env)")
        cfg = self.config.tools

        def check():
            env = sdk.env(self.data.drums_env_id, cfg.url, cfg.token_file)
            rec = env.record
            if rec.get("state") == "quarantined" and rec.get("episode") == self.data.drums_episode:
                return f"quarantined before the agent started: {rec.get('reason') or rec.get('last_error')}"
            if rec.get("state") != "ready" or rec.get("episode") != self.data.drums_episode:
                raise RuntimeError(f"env {env.id} is {rec.get('state')} at episode {rec.get('episode')}, "
                                   f"prepared at episode {self.data.drums_episode}")
            steps = step_count(env)
            if steps != self.data.drums_steps:
                raise RuntimeError(f"env {env.id} took {steps - (self.data.drums_steps or 0)} actions since it was prepared "
                                   "(an earlier attempt used it); not reusing it")
            return None
        quarantined = await asyncio.to_thread(check)
        if quarantined:                      # a gate failed already: the stop hook ends the rollout before any model call,
            trace.state.quarantined = quarantined   # and the reward drops it (invalid, not an error)

    @vf.stop
    def turn_cap(self, response: vf.Response, trace: vf.Trace) -> bool:
        """At the turn cap verifiers refuses the NEXT model call, after the harness already ran the last response's tool
        calls; their results would never reach the trace while their effect on the desktop is scored. So the response
        that is the last allowed turn ends the rollout here, before the harness sees it: its tool calls are not executed.
        (Found in the real-model acceptance: 6 Calc traces ran a 15th action whose screenshot was never recorded.)"""
        cap = self.data.drums_turn_cap
        calls = response.message.tool_calls
        if not (cap and calls and trace.num_turns + 1 >= cap):
            return False
        rules = self.rules
        if rules and rules.require_done and any(c.name == R.DONE_TOOL for c in calls):
            trace.state.done_called = True     # the last allowed reply says done; nothing of it runs on the desktop
        return True

    @property
    def rules(self) -> R.Rules | None:
        """The task's rules (rules.py), or None: today's behaviour."""
        return R.parse_rules(self.data.osworld)

    @vf.stop
    def done_called(self, trace: vf.Trace) -> bool:
        """The agent called computer_done (task rules): end the rollout before the next model call."""
        return bool(getattr(trace.state, "done_called", False))

    @vf.stop
    def env_failed(self, trace: vf.Trace) -> bool:
        """End the rollout before the next model call once the env failed (tools.py records it)."""
        return bool(trace.state.infra_error or trace.state.quarantined)

    @vf.reward
    async def task_success(self, trace: vf.Trace) -> float | None:
        if trace.state.infra_error:
            raise RuntimeError(f"Drums env failed during the episode: {trace.state.infra_error}")
        cfg = self.config.tools
        if trace.state.quarantined:          # a gate failed mid-episode: invalid, never scored
            def gates():
                return sdk.env(self.data.drums_env_id, cfg.url, cfg.token_file).gates()
            g = await asyncio.to_thread(gates)
            v = g.get("validity") or {}
            trace.info["drums"] = {"env": self.data.drums_env_id, "episode": g.get("episode"), "valid": False,
                                   "verdict": v.get("verdict"), "failed_gates": v.get("gates", []), "score": None,
                                   "quarantined": trace.state.quarantined, "actions": trace.state.actions,
                                   "parent": self.data.drums_parent}
            if self.data.drums_transcript:
                trace.info["drums"]["transcript"] = list(trace.state.transcript)
            trace.record_metric("drums_valid", 0.0)
            trace.drop(f"drums_invalid:{v.get('verdict')}:{','.join(map(str, v.get('gates', []))) or 'quarantined'}")
            return None

        rules = self.rules

        def verify():
            env = sdk.env(self.data.drums_env_id, cfg.url, cfg.token_file)
            terminal = None
            if rules and rules.terminal_blocked:   # before the verifier: its postconfig must not count as terminal use
                res = env.step(R.detect_step()).get("result") or {}
                terminal = R.parse_detect(res.get("output") if isinstance(res, dict) else None)
            t0 = time.monotonic()
            r = env.verify(strict=False)
            return r, time.monotonic() - t0, terminal
        r, dt, terminal = await asyncio.wait_for(asyncio.to_thread(verify), self.config.verify_timeout_s)
        info = {"env": r.env_id, "episode": r.episode, "task": r.task_id, "valid": r.valid, "verdict": r.verdict,
                "failed_gates": r.bad_gates, "score": r.score, "checker_error": r.checker_error, "verify_s": round(dt, 3),
                "actions": trace.state.actions, "invalid_actions": trace.state.invalid_actions, "parent": self.data.drums_parent,
                "audit": getattr(r, "audit", None) or {}, "audit_flags": getattr(r, "audit_flags", []),
                "trusted": getattr(r, "trusted", None)}
        if rules:
            info["rules"] = {"require_done": rules.require_done, "terminal": "blocked" if rules.terminal_blocked else "allowed",
                             "scope": "expect_only" if rules.scope_expect_only else "strict" if rules.scope_strict else "any"}
            info["done_called"] = bool(trace.state.done_called)
            if rules.terminal_blocked:
                info["terminal_used"] = terminal or []
        if self.data.drums_transcript:
            info["transcript"] = list(trace.state.transcript)
        trace.info["drums"] = info
        trace.record_metric("drums_valid", float(r.valid))
        if info["trusted"] is not None:
            trace.record_metric("drums_reward_trusted", float(bool(info["trusted"])))
        trace.record_metric("drums_actions", float(trace.state.actions))
        info["invalid_by"] = (getattr(r, "raw", None) or {}).get("invalid_by")
        if not r.valid and info["invalid_by"] == "agent":   # before the checker error: a crashed app's checker may fail too
            trace.record_metric("drums_app_crashed", 1.0)
            info["rule_failed"] = APP_CRASHED
            return 0.0
        if r.checker_error is not None:
            raise RuntimeError(f"OSWorld checker failed on env {r.env_id}: {r.checker_error}")
        defects = [str(d.get("label")) for d in ((getattr(r, "raw", None) or {}).get("env_defects") or []) if isinstance(d, dict)]
        if defects:
            info["env_defects"] = defects                # a known defect of the desktop image: named, never the agent's
        if not r.valid:
            trace.drop(f"drums_invalid:{r.verdict}:{','.join(defects or map(str, r.bad_gates)) or '-'}")
            return None                        # no reward at all: never a normal 0
        if rules:                              # the task's rules gate a valid score (a valid 0, never a drop)
            if rules.require_done:
                trace.record_metric("drums_done_called", float(bool(trace.state.done_called)))
            if rules.terminal_blocked:
                trace.record_metric("drums_terminal_used", float(bool(terminal)))
            if rules.terminal_blocked and terminal:
                info["rule_failed"] = R.TERMINAL_USED
                return 0.0
            if rules.require_done and not trace.state.done_called:
                info["rule_failed"] = "done not called"
                return 0.0
            if rules.scope_strict and r.score and R.scope_failed(info["audit"], rules.scope_expect_only):
                info["rule_failed"] = R.SCOPE_VIOLATION
                return 0.0
        return float(r.score)


APP_CRASHED = "app crashed"


class DrumsTasksetConfig(vf.TasksetConfig):
    task_ids: list[str] = Field(default_factory=lambda: ["e0df059f-28a6-4169-924f-b9623e7184cc"])
    """OSWorld task ids (or unique prefixes >= 8 chars), fetched from drumsd's pinned OSWorld checkout."""
    tasks_dir: str | None = None
    """Read the task JSONs from this directory (<id>.json) instead of drumsd."""
    image: str = "osworld-ubuntu"
    url: str | None = None
    token_file: str | None = None
    task: DrumsTaskConfig = DrumsTaskConfig()


class DrumsTaskset(vf.Taskset[DrumsTask, DrumsTasksetConfig]):
    def load(self) -> Iterator[DrumsTask]:
        cfg = self.config
        for tid in cfg.task_ids:
            if cfg.tasks_dir:
                hits = [f for f in os.listdir(cfg.tasks_dir) if f.startswith(tid) and f.endswith(".json")]
                if len(hits) != 1:
                    raise FileNotFoundError(f"task {tid!r}: {len(hits)} matches in {cfg.tasks_dir}")
                with open(os.path.join(cfg.tasks_dir, hits[0])) as f:
                    osw = json.load(f)
            else:
                osw = sdk.client(cfg.url, cfg.token_file).task(tid)
            yield DrumsTask(DrumsTaskData(id=osw["id"], name=osw["id"][:8], prompt=None, osworld=osw, drums_image=cfg.image),
                            cfg.task)


class DrumsEnvConfig(vf.EnvConfig):
    agent: vf.AgentConfig = vf.AgentConfig(harness={"id": "drums-chat", "images_to_keep": 5}, runtime={"type": "subprocess"})
    """drums-chat = verifiers' null chat loop plus the scalecua_rl visual-context window (drums_chat/__init__.py)."""
    fork_n: int = Field(0, ge=0)
    """0: one env per episode. N > 0: one parent env, `prefix`, then N forked children, one agent each (a GRPO group)."""
    prefix: list[str | dict] = Field(default_factory=list)
    """Actions run on the parent before the fork (the reached state the group starts from): pyautogui code, or an SDK
    action dict such as {"type": "launch", "command": [...]}."""
    child_prefix: list[str | dict] = Field(default_factory=list)
    """Actions run on every child right after the fork, before its agent starts (e.g. a negative control that ends a
    restored process inside the 5 s alive window). Errors are recorded; the child's verdict decides what happens."""
    settle_s: float = 3.0
    """Seconds between the last prefix action and the fork (lets exiting processes finish before the capture)."""
    record_path: str | None = None
    """Append one JSON line per scored trace (default $DRUMS_RECORD, else no record)."""
    max_concurrent_agents: int | None = Field(8, ge=1)
    transcript: bool = True
    """Record each episode's action list (tool, arguments cut to 200 characters, result status, latency) and per-turn token
    counts in the record row and in trace.info["drums"]["transcript"]. False: counts only, as in 0.2.2."""
    verifier_files: list[str] = Field(default_factory=list)
    """Verifier files the tasks name by hash (`evaluator.verifier_sha256`). Before a task's first create the env asks
    the host for each hash and uploads the local file when it is missing (the bundled drums_t6 is always known)."""
    admission_wait_s: float = Field(900.0, ge=0)
    """drumsd refuses a create or fork with HTTP 429 (`drums.Overloaded`) when the host is near its memory floor; nothing was
    started, so the episode waits and asks again (backoff 2 s doubling to 30 s) for up to this many seconds before it fails.
    Every wait is recorded (`admission_waits`)."""
    unavailable_wait_s: float = Field(120.0, ge=0)
    """A create or fork the gateway answers with 503 and `details.started: false` (its control-plane database did not
    answer, so no desktop was started) is asked again, with the same backoff and at least the reply's Retry-After, for
    up to this many seconds. A 503 that may have started a desktop (`started: "unknown"`) is never retried here.
    Every wait is recorded in `admission_waits` with reason `unavailable`."""
    refused_creates_max: int = Field(8, ge=1)
    """Circuit breaker: after this many desktop creates or forks in a row refused with a 4xx (429 and 408 excepted),
    this process stops asking for desktops (see Stop signals above). A stop code stops it at the first refusal."""


def turn_tokens(trace) -> list[dict]:
    """Per model call: prompt tokens (cache reads included), cached tokens, completion tokens, seconds. The token fields are
    None when the client did not report usage for that call."""
    out = []
    for i, call in enumerate(getattr(trace, "calls", None) or []):
        u = getattr(call, "usage", None)
        span = getattr(call, "time", None)
        dur = getattr(span, "duration", None)
        cached = getattr(u, "cached_input_tokens", None) if u is not None else None
        prompt = (getattr(u, "prompt_tokens", 0) + (cached or 0)) if u is not None else None
        out.append({"turn": i, "prompt_tokens": prompt, "cached_tokens": cached,
                    "completion_tokens": getattr(u, "completion_tokens", None) if u is not None else None,
                    "s": round(dur, 3) if isinstance(dur, (int, float)) else None})
    return out


def _first_message(instruction: str, png: bytes, obs, style: str = "drums") -> list:
    url = A.data_url(A.observation(png, obs))
    if style == "scalecua":          # the ScaleCUA agent's messages[1]: the screenshot first, then the instruction
        return [vf.UserMessage(content=[vf.ImageUrlContentPart(image_url=vf.ImageUrlSource(url=url)),
                                        vf.TextContentPart(text=instruction)])]
    return [vf.UserMessage(content=[
        vf.TextContentPart(text=f"Task: {instruction}"),
        vf.ImageUrlContentPart(image_url=vf.ImageUrlSource(url=url)),
    ])]


def _details(e) -> dict:
    body = getattr(e, "body", None)
    d = body.get("details") if isinstance(body, dict) else None
    return d if isinstance(d, dict) else {}


def nothing_started(e) -> bool:
    """A 503 whose body says no desktop was started (`details.started` is false): the gateway's answer when its
    control-plane database did not answer a create. Anything else (no reply, a desktop that may exist) is not safe."""
    return getattr(e, "status", None) == 503 and _details(e).get("started") is False


# Refusals that waiting does not lift: the run's or the workspace's spend cap, no credits, a run that has ended.
STOP_CODES = frozenset({"budget_exceeded", "workspace_budget_exceeded", "credits_required",
                        "run_cancelled", "run_stopped", "run_ended"})
log = logging.getLogger("drums_verifiers")
_SPACES_LOGGED: set = set()


def coordinate_space(tools) -> str:
    """The coordinate space the model is told and the tools apply, logged once per process (and recorded per row)."""
    space = (("relative_1000" if tools.relative_coordinates else "pixels") if tools.style == "scalecua"
             else tools.coordinates)
    if (tools.style, space) not in _SPACES_LOGGED:
        _SPACES_LOGGED.add((tools.style, space))
        log.warning("drums_verifiers: coordinates=%s (tools style %s)", space, tools.style)
    return space


class TrainingStopped(RuntimeError):
    """Raised instead of a desktop create once this process has a stop signal; no request is made."""


def refusal(e) -> dict | None:
    """{"status", "code"} of a create or fork the server refused with a 4xx (408 and 429 are not refusals: 429 is
    admission, retried by _admitted), or None."""
    st = getattr(e, "status", None)
    if not isinstance(st, int) or not 400 <= st < 500 or st in (408, 429):
        return None
    body = getattr(e, "body", None)
    code = body.get("code") if isinstance(body, dict) else None
    return {"status": st, "code": code if isinstance(code, str) else None}


def is_stop(ref: dict | None) -> bool:
    return bool(ref) and (ref.get("code") in STOP_CODES or ref.get("status") == 402)


class Breaker:
    """Per process: the consecutive refused creates, and the stop reason once there is one. The reason also goes to
    $DRUMS_STOP_FILE (JSON), so the runner and the other env worker processes see it."""

    def __init__(self):
        self.refused = 0
        self.reason: str | None = None

    def stopped(self) -> str | None:
        if self.reason:
            return self.reason
        path = os.environ.get("DRUMS_STOP_FILE")
        if path and os.path.exists(path):
            try:
                with open(path) as f:
                    self.reason = str(json.load(f).get("reason") or "a stop signal")
            except (OSError, ValueError):
                self.reason = "a stop signal"
            return self.reason
        return None

    def admitted(self) -> None:
        self.refused = 0

    def refuse(self, ref: dict, message: str, limit: int) -> str | None:
        """Count one refused create; returns the stop reason when this refusal stops the process."""
        self.refused += 1
        what = f"HTTP {ref['status']}{' ' + ref['code'] if ref.get('code') else ''}"
        if is_stop(ref):
            reason = f"Drums refused a desktop for this run ({what}): {message[:300]}"
        elif self.refused >= limit:
            reason = f"{self.refused} desktop creates in a row were refused (last: {what}: {message[:300]})"
        else:
            return None
        if not self.reason:
            self.reason = reason
            log.error("drums_verifiers: stopping, no more desktops will be asked for: %s", reason)
            print(f"ERROR drums_verifiers: stopping, no more desktops will be asked for: {reason}", file=sys.stderr, flush=True)
            path = os.environ.get("DRUMS_STOP_FILE")
            if path:
                try:
                    tmp = f"{path}.{os.getpid()}.tmp"
                    with open(tmp, "w") as f:
                        json.dump({"reason": reason, "status": ref["status"], "code": ref.get("code"),
                                   "stop_code": is_stop(ref), "t": time.time(), "pid": os.getpid()}, f)
                    os.replace(tmp, path)
                except OSError as err:
                    log.error("drums_verifiers: could not write the stop file %s: %s", path, err)
        return self.reason


BREAKER = Breaker()


class Ledger:
    """The desktops this process holds, appended to $DRUMS_DESKTOPS_FILE (one JSON line per open or close, written with
    one O_APPEND write so the lines of several worker processes never mix). Off without the variable; never raises."""

    def _write(self, op: str, ids) -> None:
        path = os.environ.get("DRUMS_DESKTOPS_FILE")
        ids = [str(i) for i in ids if i]
        if not path or not ids:
            return
        data = "".join(json.dumps({"op": op, "id": i, "t": round(time.time(), 3), "pid": os.getpid()}) + "\n" for i in ids)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, data.encode())
            finally:
                os.close(fd)
        except OSError as err:
            log.warning("drums_verifiers: could not write the desktops file %s: %s", path, err)

    def opened(self, *ids) -> None:
        self._write("open", ids)

    def closed(self, *ids) -> None:
        self._write("close", ids)


LEDGER = Ledger()


def upstream_of(e) -> str | None:
    up = _details(e).get("upstream")
    return up.get("service") if isinstance(up, dict) else None


class DrumsEnv(vf.Env[DrumsEnvConfig]):
    def _client(self):
        tc = self.taskset.config
        return sdk.client(tc.url, tc.token_file)

    async def _admitted(self, fn, *args, waits: list):
        """fn(*args) in a thread, asked again while nothing was started: drumsd answers 429 Overloaded (up to
        admission_wait_s), or the gateway answers 503 with `details.started: false` (up to unavailable_wait_s)."""
        import drums
        overloaded = getattr(drums, "Overloaded", None) or type("NoOverloadedInThisSDK", (Exception,), {})  # SDK < 0.2.3
        unavailable = getattr(drums, "DaemonUnavailable", None) or type("NoDaemonUnavailableInThisSDK", (Exception,), {})
        t0, delay = time.monotonic(), 2.0
        while True:
            try:
                return await asyncio.to_thread(fn, *args)
            except overloaded as e:
                if time.monotonic() - t0 + delay > self.config.admission_wait_s:
                    raise
                waits.append({"op": getattr(fn, "__name__", "?"), "reason": getattr(e, "reason", None), "wait_s": delay,
                              "admission": getattr(e, "admission", None), "t": round(time.time(), 3)})
                wait = delay
            except unavailable as e:
                if not nothing_started(e):
                    raise
                ra = getattr(e, "retry_after", None)
                wait = max(delay, float(ra)) if isinstance(ra, (int, float)) else delay
                if time.monotonic() - t0 + wait > self.config.unavailable_wait_s:
                    raise
                waits.append({"op": getattr(fn, "__name__", "?"), "reason": "unavailable", "wait_s": wait,
                              "upstream": upstream_of(e), "t": round(time.time(), 3)})
            await asyncio.sleep(wait)
            delay = min(30.0, delay * 2)

    async def _cleanup(self, what: str, fn, episode_id: str, task_id, env_id: str | None = None) -> None:
        """Close an env or delete a fork state. A DELETE is not retried by the SDK, so a drumsd restart at that moment
        (systemd brings it back in about a second) would leave the env or state behind: retry while drumsd is unreachable,
        up to 120 s. An env already gone counts as closed. A cleanup that still fails is recorded, never silent."""
        import drums
        unavailable = getattr(drums, "DaemonUnavailable", ())
        gone = getattr(drums, "NotFound", ())
        t0, delay, err = time.monotonic(), 0.5, None
        while True:
            try:
                await asyncio.to_thread(fn)
                LEDGER.closed(env_id)
                return
            except gone:
                LEDGER.closed(env_id)
                return
            except unavailable as e:
                err = e
                if time.monotonic() - t0 > 120:
                    break
                await asyncio.sleep(delay)
                delay = min(10.0, delay * 2)
            except Exception as e:  # noqa: BLE001
                err = e
                break
        self._record({"t": time.time(), "episode_id": episode_id, "task": task_id, "cleanup_failed": what,
                      "error": f"{type(err).__name__}: {err}"[:300], "reward": None})

    def _ensure_verifiers(self, c, osw: dict) -> None:
        """The task's verifiers by hash on the host (uploaded once per process and host)."""
        cache = getattr(self, "_verifier_cache", None)
        if cache is None:
            cache = self._verifier_cache = {}
        ensure_verifiers(c, [osw], sources_from_files(self.config.verifier_files), cache.setdefault(c.url, {}))

    def _record(self, row: dict) -> None:
        eid = row.get("episode_id")
        if eid:
            self._rows = getattr(self, "_rows", {})
            self._rows[eid] = self._rows.get(eid, 0) + 1
        path = self.config.record_path or os.environ.get("DRUMS_RECORD")
        if not path:
            return
        with open(path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    async def _play(self, task: DrumsTask, agents, env, parent: str | None, episode_id: str, extra: dict) -> None:
        tools = task.config.tools
        obs = (tools.obs_width, tools.obs_height)
        space = coordinate_space(tools)
        png = await asyncio.to_thread(env.screenshot)
        steps0 = await asyncio.to_thread(step_count, env)
        rec = FrameRecorder.for_env(env.id, getattr(env, "record", None), task.data.osworld)
        if rec is not None:
            await asyncio.to_thread(rec.write_frame, png, None)
        child = task.with_data(drums_steps=steps0, drums_turn_cap=self.config.agent.max_turns,
            drums_transcript=self.config.transcript, drums_frames=str(rec.root) if rec else None,
            prompt=_first_message(task.data.osworld.get("instruction", ""), png, obs, tools.style),
            system_prompt=system_prompt(tools.style, obs, tools.coordinates, task.rules),
            drums_env_id=env.id, drums_episode=env.record.get("episode"), drums_parent=parent)
        t0 = time.time()
        trace = await agents.agent.run(child)
        d = trace.info.get("drums") or {}
        if self.config.transcript:
            st = getattr(trace, "state", None)    # from the state, so an errored episode keeps its actions too
            extra = {**extra, "transcript": list(getattr(st, "transcript", None) or d.get("transcript") or []),
                     "turn_tokens": turn_tokens(trace)}
        self._record({"t": time.time(), "episode_id": episode_id, "task": task.data.osworld.get("id"), "env": env.id,
                      "parent": parent, "drums_episode": env.record.get("episode"), "valid": d.get("valid"),
                      "verdict": d.get("verdict"), "failed_gates": d.get("failed_gates"), "score": d.get("score"),
                      "checker_error": d.get("checker_error"), "audit_flags": d.get("audit_flags"), "trusted": d.get("trusted"),
                      **({k: d.get(k) for k in ("rules", "done_called", "terminal_used", "rule_failed") if k in d}),
                      "reward": trace.reward if (trace.ok and not trace.is_dropped) else None,
                      "rewards": {k: (v.value if v is not None else None) for k, v in trace.rewards.items()},
                      "dropped": trace.dropped, "ok": trace.ok, "errors": [e.type + ": " + e.message[:300] for e in trace.errors],
                      "turns": trace.num_turns, "actions": d.get("actions"), "stop": trace.stop_condition,
                      "agent_s": round(time.time() - t0, 3), "coordinates": space, **extra})
        if rec is not None:
            reward = trace.reward if (trace.ok and not trace.is_dropped) else None
            await asyncio.to_thread(rec.finish, {"episode_id": episode_id, "task": task.data.osworld.get("id"), "reward": reward,
                                                 "valid": d.get("valid"), "turns": trace.num_turns})

    async def run(self, task: DrumsTask, agents) -> None:
        c = self._client()
        episode_id = uuid.uuid4().hex[:12]
        osw = task.data.osworld
        made = []
        failed_ids: list = []     # envs drumsd created that never came up (a failed create, failed fork children): closed too
        waits: list = []
        stage = "create"
        try:
            t0 = time.monotonic()
            why = BREAKER.stopped()
            if why:
                raise TrainingStopped(f"not asking for a desktop: {why}")
            if task_hashes(osw):
                await asyncio.to_thread(self._ensure_verifiers, c, osw)
            # the task's rules (rules.py): a blocked terminal adds its setup step; a malformed rule fails here
            parent = await self._admitted(c.create, task.data.drums_image, R.with_rule_setup(osw), waits=waits)
            LEDGER.opened(parent.id)
            BREAKER.admitted()
            made.append(parent)
            await asyncio.to_thread(parent.wait_valid)
            ready_s = time.monotonic() - t0
            stage = "play"
            if not self.config.fork_n:
                await self._play(task, agents, parent, None, episode_id, {"mode": "single", "ready_s": round(ready_s, 3),
                                                                           "admission_waits": waits})
                return
            stage = "prefix"
            for code in self.config.prefix:
                act = code if isinstance(code, dict) else {"type": "pyautogui", "code": code}
                await asyncio.to_thread(parent.step, act)
            await asyncio.sleep(self.config.settle_s)
            import drums
            t1 = time.monotonic()
            failed = []
            stage = "fork"
            try:
                kids = await self._admitted(parent.fork, self.config.fork_n, waits=waits)
            except drums.ForkError as e:        # usable children still play; the failed ones are recorded, never scored
                kids, failed = e.ok, e.failed
                failed_ids.extend(i for i in (getattr(f, "env_id", None) for f in failed) if i)
            fork_s = time.monotonic() - t1
            LEDGER.opened(*[k.id for k in kids], *failed_ids)
            made.extend(kids)
            for i, f in enumerate(failed):
                self._record({"t": time.time(), "episode_id": episode_id, "task": osw.get("id"), "parent": parent.id,
                              "env": getattr(f, "env_id", None), "fork_child_failed": True, "error": str(f)[:500],
                              "verdict": (getattr(f, "record", {}) or {}).get("validity", {}).get("verdict"),
                              "reward": None, "mode": "fork"})
            if not kids:
                raise RuntimeError(f"fork({self.config.fork_n}) gave no usable child: {[str(f)[:200] for f in failed]}")
            async def child_prefix(k):
                out = []
                for code in self.config.child_prefix:
                    act = code if isinstance(code, dict) else {"type": "pyautogui", "code": code}
                    try:
                        await asyncio.to_thread(k.step, act)
                        out.append("ok")
                    except Exception as e:  # noqa: BLE001 - recorded; the gates judge the child
                        out.append(f"{type(e).__name__}: {e}"[:200])
                return out
            cp = await asyncio.gather(*[child_prefix(k) for k in kids]) if self.config.child_prefix else []
            stage = "play"
            extra = {"mode": "fork", "admission_waits": waits, "child_prefix": cp[0] if cp else None, "fork_n": self.config.fork_n, "fork_ok": len(kids), "fork_failed": len(failed),
                     "fork_s": round(fork_s, 3), "ready_s": round(ready_s, 3)}
            await asyncio.gather(*[self._play(task, agents, k, parent.id, episode_id, extra) for k in kids])
        except Exception as e:
            fid = getattr(e, "env_id", None)
            if fid and fid not in {x.id for x in made} and fid not in failed_ids:
                failed_ids.append(fid)
                LEDGER.opened(fid)
            ref = refusal(e) if stage in ("create", "fork") else None
            if ref:
                BREAKER.refuse(ref, str(getattr(e, "message", None) or e), self.config.refused_creates_max)
            # an episode that ends before any trace was scored (no desktop, refused fork, ...) still gets one record row,
            # so it is counted as failed instead of silently missing; prime-rl records it as an errored episode
            if not getattr(self, "_rows", {}).get(episode_id):
                self._record({"t": time.time(), "episode_id": episode_id, "task": osw.get("id"),
                              "env": made[0].id if made else getattr(e, "env_id", None), "episode_failed": stage,
                              "env_create_failed": stage == "create", "error": f"{type(e).__name__}: {e}"[:500],
                              "reward": None, "ok": False, "errors": [f"{type(e).__name__}: {str(e)[:300]}"],
                              "admission_waits": waits, "mode": "fork" if self.config.fork_n else "single",
                              **({"refused": ref} if ref else {})})
            raise
        finally:
            states = {str(k.from_state) for k in made[1:]}
            tid = osw.get("id")
            for e in made:
                await self._cleanup(f"close {e.id}", e.close, episode_id, tid, e.id)
            tc = self.taskset.config
            for fid in failed_ids:      # a down env left by a failed restore stays in drumsd's live list until closed
                await self._cleanup(f"close {fid}", lambda i=fid: sdk.env(i, tc.url, tc.token_file).close(), episode_id, tid, fid)
            for st in states:
                await self._cleanup(f"delete_state {st}", lambda st=st: c.delete_state(st), episode_id, tid)
