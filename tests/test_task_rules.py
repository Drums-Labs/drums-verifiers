"""Task rules (rules.py): require_done and a blocked terminal, offline. The eval worker in the drums monorepo keeps the
same names, sentences and scripts (its test pins SCRIPTS_SHA256 too)."""
import asyncio
import os
import pty
import shutil
import subprocess
import types

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer

from drums_verifiers import actions as A
from drums_verifiers import rules as R
from drums_verifiers import sdk
from drums_verifiers.taskset import SYSTEM_PROMPT, DrumsTask, DrumsTaskData, system_prompt
from drums_verifiers.tools import ComputerConfig, ComputerToolset, DrumsState, HybridToolset

SCRIPTS_SHA256 = "662d6a079da927b06e44c722b401cc95d11fe53ed09cf44aebf8d42f604d89f3"

BOTH = {"require_done": True, "terminal": "blocked"}


# --- parsing ---------------------------------------------------------------------------------------------------------

def test_absent_rules_are_none_and_bad_rules_are_refused():
    assert R.parse_rules({"id": "x"}) is None and R.parse_rules(None) is None
    assert R.parse_rules({"drums_rules": {}}) == R.Rules()
    assert R.parse_rules({"drums_rules": BOTH}) == R.Rules(require_done=True, terminal_blocked=True)
    assert R.parse_rules({"drums_rules": {"terminal": "allowed"}}) == R.Rules()
    assert R.parse_rules({"drums_rules": {"scope": "strict"}}) == R.Rules(scope_strict=True)
    assert R.parse_rules({"drums_rules": {"scope": "any"}}) == R.Rules()
    for bad in ([], {"require_done": "yes"}, {"terminal": "off"}, {"done": True}, {"scope": "loose"}):
        with pytest.raises(R.RulesError):
            R.parse_rules({"drums_rules": bad})


def test_terminal_shortcuts():
    for keys in (["ctrl", "alt", "t"], ["alt", "ctrl", "T"], ["control", "option", "t"], ["win", "t"], ["super", "t"],
                 ["alt", "f2"], ["ctrl", "alt", "shift", "t"]):
        assert R.terminal_key(keys), keys
    for keys in (["ctrl", "t"], ["ctrl", "shift", "t"], ["alt", "t"], ["f2"], ["ctrl", "s"], ["enter"]):
        assert not R.terminal_key(keys), keys


def test_setup_step_is_appended_once_and_only_for_a_blocked_terminal():
    task = {"id": "x", "config": [{"type": "sleep", "parameters": {"seconds": 1}}], "evaluator": {}}
    assert R.with_rule_setup(task) is task
    done_only = {**task, "drums_rules": {"require_done": True}}
    assert R.with_rule_setup(done_only) is done_only
    blocked = {**task, "drums_rules": BOTH}
    out = R.with_rule_setup(blocked)
    assert out is not blocked and blocked["config"] == task["config"]            # the input is not changed
    assert out["config"][:-1] == task["config"]
    assert out["config"][-1] == {"type": "execute", "parameters": {"command": ["bash", "-c", R.TERMINAL_SETUP_SCRIPT],
                                                                     "shell": False}}
    assert R.with_rule_setup(out) is out                                          # already there: not twice
    assert "sudo" not in R.TERMINAL_SETUP_SCRIPT                                   # never a root (provisioning) step
    assert len(R.TERMINAL_SETUP_SCRIPT) <= 8192 and len(R.TERMINAL_DETECT_SCRIPT) <= 8192   # drumsd's argv limit


def test_detector_output():
    assert R.parse_detect("drums-terminal: none\n") == []
    assert R.parse_detect("x\ndrums-terminal: shell history\n") == ["shell", "history"]
    assert R.parse_detect("") == ["no_report"] and R.parse_detect(None) == ["no_report"]


def test_scripts_are_pinned():
    # the eval worker's test (services/evals/test/task-rules.test.ts) pins the same hash
    assert R.scripts_sha256() == SCRIPTS_SHA256


@pytest.mark.skipif(not shutil.which("bash"), reason="no bash")
def test_scripts_detect_an_interactive_shell_history_and_a_deleted_marker(tmp_path):
    env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"], "TERM": "dumb"}

    def sh(script, *a):
        return subprocess.run(["bash", "-c", script, *a], env=env, capture_output=True, text=True, timeout=60)

    def detect():
        r = sh(R.TERMINAL_DETECT_SCRIPT)
        assert r.returncode == 0, r.stderr
        return R.parse_detect(r.stdout)

    (tmp_path / ".bash_history").write_text("ls\n")
    assert sh(R.TERMINAL_SETUP_SCRIPT).returncode == 0
    assert "drums-terminal-rule" in (tmp_path / ".bashrc").read_text()
    assert sh(R.TERMINAL_SETUP_SCRIPT).returncode == 0                        # a reset runs it again: one hook
    assert (tmp_path / ".bashrc").read_text().count("drums-terminal-rule") == 1
    assert detect() == []
    sh("python3 -c 'print(1)' >/dev/null; ls >/dev/null")                     # non-interactive commands: not a terminal
    assert detect() == []
    subprocess.run(["bash", "-i", "-c", "true"], env=env, capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
    assert detect() == []                                                    # bash -i with no tty (VS Code at start)
    leader, follower = pty.openpty()
    try:
        subprocess.run(["bash", "-i", "-c", "true"], env=env, capture_output=True, timeout=60, stdin=follower)
    finally:
        os.close(leader)
        os.close(follower)
    assert "shell" in detect()                                               # bash -i on a terminal
    (tmp_path / ".cache" / "drums" / "terminal-used").write_text("")
    with open(tmp_path / ".bash_history", "a") as f:
        f.write("libreoffice --headless --convert-to csv a.xlsx\n")
    assert detect() == ["history"]
    (tmp_path / ".cache" / "drums" / "terminal-used").unlink()
    assert "marker" in detect()


# --- the tools -------------------------------------------------------------------------------------------------------

class FakeEnv:
    def __init__(self):
        self.code = []

    def step(self, action):
        self.code.append(action["code"])
        return {"result": {"returncode": 0}}

    def screenshot(self):
        return bytes.fromhex("89504e470d0a1a0a0000000d49484452") + (1280).to_bytes(4, "big") + (720).to_bytes(4, "big")


def toolset(rules=None, cls=ComputerToolset, **cfg):
    ts = cls(ComputerConfig(pause_s=0, **cfg))
    ts.state_obj = DrumsState()

    async def pull():
        return ts.state_obj
    ts._pull_state = pull
    ts.env, ts.screen, ts.transcript_on, ts.frames = FakeEnv(), (1920, 1080), True, None
    osw = {"id": "x", **({"drums_rules": rules} if rules is not None else {})}
    ts.rules = R.parse_rules(osw) or R.Rules()      # what setup_task reads from the task
    mcp = MCPServer("computer")
    ts.register(mcp)
    return ts, mcp


async def call(mcp, name, args):
    async with Client(mcp) as c:
        r = await c.call_tool(name, args)
    return r.content[0].text


def names(mcp):
    return [t.name for t in asyncio.run(mcp.list_tools())]


@pytest.mark.parametrize("coordinates", ["pixels", "relative_1000"])
def test_done_tool_only_with_the_rule(coordinates):
    assert "done" not in names(toolset(coordinates=coordinates)[1])
    assert "done" not in names(toolset({"terminal": "blocked"}, coordinates=coordinates)[1])
    ts, mcp = toolset({"require_done": True}, coordinates=coordinates)
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert "done" in tools and tools["done"].description == R.DONE_DESCRIPTION
    assert tools["done"].input_schema.get("properties") in ({}, None)


def test_done_ends_the_actions(monkeypatch):
    monkeypatch.setattr(A, "observation", lambda png, obs: png)
    ts, mcp = toolset({"require_done": True})
    assert asyncio.run(call(mcp, "click", {"x": 5, "y": 5})) == "click(5, 5, left, 1): done."
    assert asyncio.run(call(mcp, "done", {})) == R.DONE_TEXT
    assert ts.state_obj.done_called is True
    assert asyncio.run(call(mcp, "key", {"keys": "ctrl+s"})) == R.AFTER_DONE_TEXT   # a call after done does nothing
    assert len(ts.env.code) == 1
    assert [e["tool"] for e in ts.state_obj.transcript] == ["computer_click", "computer_done", "computer_key"]


@pytest.mark.parametrize("cls", [ComputerToolset, HybridToolset])
def test_terminal_shortcut_refused_only_when_blocked(cls, monkeypatch):
    monkeypatch.setattr(A, "observation", lambda png, obs: png)
    ts, mcp = toolset(cls=cls)
    assert asyncio.run(call(mcp, "key", {"keys": "ctrl+alt+t"})) == "key('ctrl+alt+t'): done."
    ts, mcp = toolset({"terminal": "blocked"}, cls=cls)
    out = asyncio.run(call(mcp, "key", {"keys": "ctrl+alt+t"}))
    assert out == "Invalid action: this task must be done without a terminal; key('ctrl+alt+t') is not allowed"
    assert asyncio.run(call(mcp, "key", {"keys": "super+t"})).startswith("Invalid action: this task must be done without")
    assert asyncio.run(call(mcp, "key", {"keys": "ctrl+s"})) == "key('ctrl+s'): done."
    assert ts.env.code == ["pyautogui.hotkey('ctrl', 's')"] and ts.state_obj.invalid_actions == 2
    if cls is HybridToolset:
        assert asyncio.run(call(mcp, "shell", {"command": "ls"})).startswith("Invalid action: this task must be done")


# --- the prompt and the reward ---------------------------------------------------------------------------------------

def test_prompt_with_done():
    plain = system_prompt("drums", (1280, 720))
    assert plain == SYSTEM_PROMPT.format(w=1280, h=720)
    assert system_prompt("drums", (1280, 720), rules=R.Rules(terminal_blocked=True)) == plain
    done = system_prompt("drums", (1280, 720), rules=R.Rules(require_done=True))
    assert done == plain.replace("When the task is complete, reply with a short message and no tool call.", R.DONE_SENTENCE)
    assert done.endswith("When the task is complete, call computer_done; the task counts only if you call it.")
    assert system_prompt("hybrid", (1280, 720), rules=R.Rules(require_done=True)).endswith(R.DONE_SENTENCE)


class FakeVerify:
    def __init__(self, score, detect="drums-terminal: none", audit=None, invalid_by=None, checker_error=None):
        self.score, self.detect, self.steps, self.audit = score, detect, [], audit
        self.invalid_by, self.checker_error = invalid_by, checker_error

    def step(self, action):
        self.steps.append(action)
        return {"result": {"returncode": 0, "output": self.detect + "\n"}}

    def verify(self, strict=False):
        valid = self.invalid_by is None
        raw = {"valid": valid, **({"invalid_by": self.invalid_by} if self.invalid_by else {})}
        return types.SimpleNamespace(env_id="e1", episode=1, task_id="x", valid=valid, verdict="valid" if valid else "invalid",
                                     bad_gates=[] if valid else ["no_app_crash"], score=self.score,
                                     checker_error=self.checker_error, audit=self.audit, raw=raw)


def score(monkeypatch, rules, *, done=False, score=1.0, detect="drums-terminal: none", audit=None, invalid_by=None,
          checker_error=None):
    env = FakeVerify(score, detect, audit, invalid_by, checker_error)
    monkeypatch.setattr(sdk, "env", lambda *a, **k: env)
    osw = {"id": "x", **({"drums_rules": rules} if rules is not None else {})}
    task = DrumsTask(DrumsTaskData(prompt=None, osworld=osw, drums_env_id="e1"))
    metrics, dropped = {}, []
    trace = types.SimpleNamespace(state=DrumsState(done_called=done), info={},
                                  record_metric=lambda k, v: metrics.__setitem__(k, v), drop=dropped.append)
    reward = asyncio.run(task.task_success(trace))
    metrics["dropped"] = dropped
    return reward, trace.info["drums"], env.steps, metrics


def test_reward_without_rules_is_unchanged(monkeypatch):
    reward, info, steps, _ = score(monkeypatch, None)
    assert reward == 1.0 and steps == [] and "done_called" not in info and "rules" not in info


def test_require_done_gates_the_reward(monkeypatch):
    reward, info, _, m = score(monkeypatch, {"require_done": True}, done=False)
    assert reward == 0.0 and info["done_called"] is False and info["rule_failed"] == "done not called"
    assert info["score"] == 1.0 and m["drums_done_called"] == 0.0              # the checker's own score is kept
    reward, info, _, _ = score(monkeypatch, {"require_done": True}, done=True)
    assert reward == 1.0 and info["done_called"] is True and "rule_failed" not in info
    assert score(monkeypatch, {"require_done": True}, done=True, score=0.0)[0] == 0.0


def test_terminal_use_scores_zero(monkeypatch):
    reward, info, steps, m = score(monkeypatch, {"terminal": "blocked"}, detect="drums-terminal: shell process")
    assert reward == 0.0 and info["terminal_used"] == ["shell", "process"] and info["rule_failed"] == R.TERMINAL_USED
    assert steps == [R.detect_step()] and m["drums_terminal_used"] == 1.0
    reward, info, _, _ = score(monkeypatch, {"terminal": "blocked"})
    assert reward == 1.0 and info["terminal_used"] == []


CLEAN = {"flags": [], "trusted": True, "scope": {"ran": True, "changed": [], "created": [], "deleted": []}}
DIRTY = {"flags": ["scope_violation"], "trusted": False,
         "scope": {"ran": True, "changed": [], "created": ["/home/user/Desktop/helper.py"], "deleted": []}}


def test_strict_scope_scores_side_effects_zero(monkeypatch):
    strict = {"scope": "strict"}
    reward, info, _, _ = score(monkeypatch, strict, audit=CLEAN)
    assert reward == 1.0 and "rule_failed" not in info and info["rules"]["scope"] == "strict"
    reward, info, _, _ = score(monkeypatch, strict, audit=DIRTY)
    assert reward == 0.0 and info["rule_failed"] == R.SCOPE_VIOLATION and info["score"] == 1.0
    assert score(monkeypatch, strict, audit=None)[0] == 0.0                       # no scope check: not shown clean
    assert score(monkeypatch, strict, audit={"flags": ["scope_unchecked"], "scope": {"ran": False}})[0] == 0.0
    assert score(monkeypatch, None, audit=DIRTY)[0] == 1.0                         # without the rule: only reported
    assert score(monkeypatch, strict, audit=DIRTY, score=0.0)[0] == 0.0


def test_expect_only_needs_its_evaluator_scope_and_a_clean_expect_only_check():
    ev = {"scope": {"mode": "expect_only", "expected": ["~/Desktop/out.csv"]}}
    assert R.parse_rules({"evaluator": ev, "drums_rules": {"scope": "expect_only"}}) == R.Rules(scope_strict=True, scope_expect_only=True)
    for task in ({"drums_rules": {"scope": "expect_only"}}, {"evaluator": {"scope": {"roots": ["/x"]}}, "drums_rules": {"scope": "expect_only"}}):
        with pytest.raises(R.RulesError):
            R.parse_rules(task)
    clean = {"flags": [], "scope": {"ran": True, "mode": "expect_only", "changed": [], "created": [], "deleted": []}}
    assert R.scope_failed(clean, expect_only=True) is False
    assert R.scope_failed(CLEAN, expect_only=True) is True                       # an older drumsd checked less
    assert R.scope_failed({"flags": ["scope_violation"], "scope": {**clean["scope"], "changed": ["/home/user/.config/dconf/user"]}}, expect_only=True) is True


def test_done_in_the_reply_at_the_turn_cap_counts():
    data = DrumsTaskData(prompt=None, osworld={"id": "x", "drums_rules": {"require_done": True}}, drums_turn_cap=3)
    task = DrumsTask(data)
    call_ = lambda n: types.SimpleNamespace(name=n)                              # noqa: E731
    trace = types.SimpleNamespace(state=DrumsState(), num_turns=2)
    resp = types.SimpleNamespace(message=types.SimpleNamespace(tool_calls=[call_("computer_click"), call_("computer_done")]))
    assert task.turn_cap(resp, trace) is True and trace.state.done_called is True
    trace = types.SimpleNamespace(state=DrumsState(), num_turns=1)
    assert task.turn_cap(resp, trace) is False and trace.state.done_called is False
    assert task.done_called(types.SimpleNamespace(state=DrumsState(done_called=True))) is True


# --- the factory -----------------------------------------------------------------------------------------------------

def test_factory_writes_rules_into_every_task(tmp_path):
    from drums_tasks.build import generate, write
    plain, _ = generate(1, only={"files_rename"}, count=2)
    tasks, _ = generate(1, only={"files_rename"}, count=2, rules=BOTH)
    assert all("drums_rules" not in t for t in plain)
    assert [t["drums_rules"] for t in tasks] == [BOTH, BOTH]
    assert [{k: v for k, v in t.items() if k != "drums_rules"} for t in tasks] == plain   # nothing else changes
    with pytest.raises(ValueError, match="drums_rules.terminal"):      # build.py loads rules.py by path
        generate(1, only={"files_rename"}, count=1, rules={"terminal": "sometimes"})
    idx = write(str(tmp_path), 1, 1.0, only={"files_rename"}, count=1, rules=BOTH)
    assert idx["rules"] == BOTH


def test_an_app_the_agent_crashed_scores_zero_and_a_host_crash_is_dropped(monkeypatch):
    for rules in (None, {"require_done": True}):
        reward, info, _, m = score(monkeypatch, rules, done=True, score=1.0, invalid_by="agent")
        assert reward == 0.0 and info["rule_failed"] == "app crashed" and m["drums_app_crashed"] == 1.0
        assert m["dropped"] == [] and info["valid"] is False and info["score"] == 1.0   # the checker's score is kept
    # the checker of a crashed app may fail too: still the agent's 0, not an error
    assert score(monkeypatch, None, invalid_by="agent", checker_error="boom")[0] == 0.0
    reward, info, _, m = score(monkeypatch, None, invalid_by="host")
    assert reward is None and m["dropped"] and m["dropped"][0].startswith("drums_invalid") and "drums_app_crashed" not in m


def test_an_env_image_defect_is_dropped_and_named(monkeypatch):
    env = FakeVerify(1.0, invalid_by="host")
    orig = env.verify
    env.verify = lambda strict=False: (lambda r: (r.raw.update(env_defects=[{"label": "env_defect:gnome-control-c"}]), r)[1])(orig(strict))
    monkeypatch.setattr(sdk, "env", lambda *a, **k: env)
    task = DrumsTask(DrumsTaskData(prompt=None, osworld={"id": "x"}, drums_env_id="e1"))
    dropped = []
    trace = types.SimpleNamespace(state=DrumsState(), info={}, record_metric=lambda k, v: None, drop=dropped.append)
    assert asyncio.run(task.task_success(trace)) is None
    assert dropped == ["drums_invalid:invalid:env_defect:gnome-control-c"]
    assert trace.info["drums"]["env_defects"] == ["env_defect:gnome-control-c"]

