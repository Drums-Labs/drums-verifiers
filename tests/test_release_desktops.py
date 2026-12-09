"""A stopped trainer closes its desktops (run 3, 2026-12-08: an attempt hard-stopped at 01:20Z left 32 desktops leased,
about 22 minutes of their idle lease to go, until they were deleted by hand).

- DrumsEnv writes every desktop it opens and closes to $DRUMS_DESKTOPS_FILE (taskset.Ledger).
- The train command deletes what is still open whenever it stops: a clean end or stop signal, and SIGTERM (`modal app
  stop`, a preemption), where it also stops prime-rl within SIGNAL_GRACE_S and leaves the trainer run open for a retry.
- A new attempt first closes what an earlier one left.
- The trainer run is opened with release_after_s and kept alive by a small heartbeat; a retry whose trainer run was
  marked lost opens a new one.

Checked against a local HTTP server standing in for the gateway and the console, with a fake prime-rl child that opens
desktops the way the env workers do. Offline: no GPU, no Modal, no Drums host."""
import asyncio
import importlib.util
import json
import os
import signal
import sys
import textwrap
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "templates"
spec = importlib.util.spec_from_file_location("drums_rl_release", TEMPLATES / "common" / "drums_rl.py")
R = importlib.util.module_from_spec(spec)
sys.modules["drums_rl_release"] = R
spec.loader.exec_module(R)

_tspec = importlib.util.spec_from_file_location("drums_verifiers.taskset", ROOT / "src" / "drums_verifiers" / "taskset.py")
T = importlib.util.module_from_spec(_tspec)
sys.modules.setdefault("drums_verifiers.taskset_release_under_test", T)
_tspec.loader.exec_module(T)

RUN_ID = "5b1e0c7d-2a43-4f8e-9d61-7c3b2a1f0e9d"
TOKEN = "drums_sk_test_never_printed"


class Gateway:
    """/v1/runs, /v1/computers/<id> (DELETE) and the console's run status, on one port."""

    def __init__(self):
        self.calls: list[dict] = []
        self.deleted: list[str] = []
        self.delete_code: dict[str, int] = {}      # id -> status to answer (default 200)
        self.runs: dict[str, dict] = {}             # idempotency key -> run
        self.console = (200, {"id": RUN_ID, "status": "running", "status_reason": None})
        g = self

        class H(BaseHTTPRequestHandler):
            def _reply(self, code, out):
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                key = self.headers.get("Idempotency-Key")
                g.calls.append({"method": self.command, "path": self.path, "body": body, "key": key})
                p = self.path
                if self.command == "POST" and p == "/v1/runs":
                    run = g.runs.setdefault(key, {"object": "trainer_run", "id": f"trun-{len(g.runs) + 1:04d}-0000",
                                                  "status": "running", "label": "run-5b1e0c7d"})
                    return self._reply(201, run)
                if self.command == "PATCH" and p.startswith("/v1/runs/"):
                    return self._reply(202, {"status": "running", "buffered": True})
                if self.command == "POST" and p.startswith("/v1/runs/") and p.endswith("/close"):
                    return self._reply(200, {"status": body.get("status")})
                if self.command == "DELETE" and p.startswith("/v1/computers/"):
                    i = p.rsplit("/", 1)[1]
                    code = g.delete_code.get(i, 200)
                    if code == 200:
                        g.deleted.append(i)
                    return self._reply(code, {"id": i, "state": "destroyed"} if code == 200 else {"code": "x"})
                if self.command == "GET" and p.startswith(f"/console/training-runs/{RUN_ID}/recording"):
                    return self._reply(200, {"record_episodes": False})
                if self.command == "GET" and p.startswith(f"/console/training-runs/{RUN_ID}"):
                    return self._reply(*g.console)
                return self._reply(404, {"code": "not_found"})

            do_POST = do_PATCH = do_GET = do_DELETE = _handle

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def gw():
    g = Gateway()
    yield g
    g.close()


# ---- the ledger (DrumsEnv) ---------------------------------------------------------------------------------------------

class Env:
    def __init__(self, i, client, close_error=None):
        self.id, self.client, self.close_error = i, client, close_error
        self.from_state = "st_1"

    def wait_valid(self):
        pass

    def close(self):
        self.client.closed.append(self.id)
        if self.close_error:
            raise self.close_error

    def fork(self, n):
        return [Env(f"{self.id}-k{j}", self.client) for j in range(n)]


class Client:
    def __init__(self, close_error=None):
        self.closed: list[str] = []
        self.close_error = close_error

    def create(self, image, osw):
        return Env("env_parent", self, self.close_error)

    def delete_state(self, st):
        pass


def _env(client, fork_n=0, play=None):
    env = types.SimpleNamespace(config=types.SimpleNamespace(unavailable_wait_s=0, admission_wait_s=0, fork_n=fork_n,
                                                             refused_creates_max=8, prefix=[], child_prefix=[], settle_s=0),
                                taskset=types.SimpleNamespace(config=types.SimpleNamespace(url=None, token_file=None)))
    env._client = lambda: client
    env._admitted = lambda fn, *a, waits: T.DrumsEnv._admitted(env, fn, *a, waits=waits)
    env._record = lambda row: None
    env._cleanup = lambda *a, **k: T.DrumsEnv._cleanup(env, *a, **k)

    async def _play(*a, **k):
        if play:
            play()
    env._play = _play
    return env


def _episode(env):
    task = types.SimpleNamespace(data=types.SimpleNamespace(osworld={"id": "t1"}, drums_image="img"))
    return asyncio.run(T.DrumsEnv.run(env, task, agents=None))


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "BREAKER", T.Breaker())
    monkeypatch.delenv("DRUMS_STOP_FILE", raising=False)
    path = tmp_path / R.DESKTOPS_FILE
    monkeypatch.setenv("DRUMS_DESKTOPS_FILE", str(path))
    return path


def test_an_episode_writes_its_desktops_open_and_closed(ledger):
    _episode(_env(Client()))
    ops = [(json.loads(x)["op"], json.loads(x)["id"]) for x in ledger.read_text().splitlines()]
    assert ops == [("open", "env_parent"), ("close", "env_parent")]
    assert R.live_desktops(ledger) == []


def test_fork_children_are_written_and_a_failed_close_stays_open(ledger):
    import drums
    c = Client(close_error=drums.DrumsError(500, "boom", {"code": "internal"}))
    _episode(_env(c, fork_n=2))
    # the children closed; the parent's close failed, so it is still open for the train command to delete
    assert R.live_desktops(ledger) == ["env_parent"]
    opened = [json.loads(x)["id"] for x in ledger.read_text().splitlines() if json.loads(x)["op"] == "open"]
    assert opened == ["env_parent", "env_parent-k0", "env_parent-k1"]


def test_without_the_variable_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "BREAKER", T.Breaker())
    monkeypatch.delenv("DRUMS_DESKTOPS_FILE", raising=False)
    monkeypatch.chdir(tmp_path)
    _episode(_env(Client()))
    assert list(tmp_path.iterdir()) == []


# ---- release_desktops ---------------------------------------------------------------------------------------------------

def _write(path, *ops):
    with open(path, "a") as f:
        for op, i in ops:
            f.write(json.dumps({"op": op, "id": i}) + "\n")


def test_release_deletes_what_is_still_open_once(tmp_path, monkeypatch, gw, capsys):
    monkeypatch.setenv("DRUMS_URL", gw.url)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    path = tmp_path / R.DESKTOPS_FILE
    _write(path, ("open", "a"), ("open", "b"), ("close", "a"), ("open", "c"), ("open", "gone"), ("open", "stuck"))
    with open(path, "a") as f:
        f.write('{"op": "open", "id": "cut')       # a line cut by a kill is skipped
    gw.delete_code = {"gone": 410, "stuck": 403}
    out = R.release_desktops(path, "test")
    assert out == {"released": 3, "failed": 1}
    assert sorted(gw.deleted) == ["b", "c"]
    assert R.live_desktops(path) == ["stuck"]
    # a second release asks only for what is still open
    n = len([c for c in gw.calls if c["method"] == "DELETE"])
    gw.delete_code = {}
    assert R.release_desktops(path, "again") == {"released": 1, "failed": 0}
    assert len([c for c in gw.calls if c["method"] == "DELETE"]) == n + 1
    err = capsys.readouterr()
    assert "ERROR [drums_rl]" in err.err and TOKEN not in err.out + err.err


def test_release_with_nothing_open_calls_nothing(tmp_path, monkeypatch, gw):
    monkeypatch.setenv("DRUMS_URL", gw.url)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    assert R.release_desktops(tmp_path / "missing.jsonl", "test") == {"released": 0, "failed": 0}
    assert gw.calls == []


# ---- the train command ----------------------------------------------------------------------------------------------------

# prime-rl's stand-in: opens a desktop every 50 ms (written to the ledger like DrumsEnv does), closes every other one,
# and would go on for 600 s. With FAKE_RL_EXIT it ends by itself after that many seconds.
FAKE_RL = textwrap.dedent('''
    import json, os, signal, sys, time
    path = os.environ["DRUMS_DESKTOPS_FILE"]
    if os.environ.get("FAKE_RL_STUBBORN") == "1":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)       # ignores SIGTERM: needs the SIGKILL
    end = float(os.environ.get("FAKE_RL_EXIT") or 600)
    t0, n = time.time(), 0
    while time.time() - t0 < end:
        n += 1
        line = json.dumps({"op": "open", "id": f"env_{os.getpid()}_{n}"}) + "\\n"
        if n % 2 == 0:
            line += json.dumps({"op": "close", "id": f"env_{os.getpid()}_{n}"}) + "\\n"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        os.write(fd, line.encode())
        os.close(fd)
        time.sleep(0.05)
    sys.exit(0)
''')


@pytest.fixture
def train(tmp_path, monkeypatch, gw):
    monkeypatch.setenv("DRUMS_RL_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("DRUMS_RL_WEIGHTS", str(tmp_path / "weights"))
    monkeypatch.delenv("DRUMS_RL_PLATFORM", raising=False)
    for k in ("DRUMS_REPORT_URL", "DRUMS_REPORT_TOKEN", "DRUMS_CONSOLE_TOKEN", "DRUMS_CONSOLE_API", "DRUMS_TRAINING_RUN_ID",
              "DRUMS_RUN_ID", "DRUMS_RUN_LABEL", "DRUMS_STOP_FILE", "DRUMS_EPISODE_FRAMES", "DRUMS_DESKTOPS_FILE",
              "FAKE_RL_EXIT", "FAKE_RL_STUBBORN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DRUMS_URL", gw.url)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    split = tmp_path / "runs" / "tasks" / "train"
    split.mkdir(parents=True)
    (split / "tasks.jsonl").write_text(json.dumps({"id": "t1", "instruction": "x", "config": [], "evaluator": {}}) + "\n")
    fake = tmp_path / "fake_rl.py"
    fake.write_text(FAKE_RL)
    monkeypatch.setattr(R, "UV_RUN", [sys.executable, str(fake)])
    monkeypatch.setattr(R, "PRIME_RL", tmp_path)
    monkeypatch.setattr(R, "check_harness", lambda text: None)
    monkeypatch.setattr(R, "gpu_info", lambda: ("NVIDIA H200", 8))

    def config(**run):
        c = R.load_config(TEMPLATES / "rl-config.toml")
        c["drums"] = {**c["drums"], "training_run_id": RUN_ID, "console_api": gw.url + "/console", "episode_videos": False}
        c["run"] = {**c["run"], "stop_watch_s": 0.1, "console_poll_s": 0.2, "stop_grace_s": 5, **run}
        return c
    run_dir = tmp_path / "runs" / "train"
    return SimpleNamespace(config=config, run_dir=run_dir, ledger=run_dir / R.DESKTOPS_FILE)


def _signal_in(seconds, signum=signal.SIGTERM):
    def go():
        time.sleep(seconds)
        os.kill(os.getpid(), signum)
    threading.Thread(target=go, daemon=True).start()


@pytest.mark.parametrize("stubborn", [False, True], ids=["prime-rl-stops", "prime-rl-ignores-sigterm"])
def test_sigterm_stops_prime_rl_and_closes_its_desktops(train, gw, capsys, monkeypatch, stubborn):
    if stubborn:
        monkeypatch.setenv("FAKE_RL_STUBBORN", "1")
    before = signal.getsignal(signal.SIGTERM)
    _signal_in(1.5)
    t0 = time.monotonic()
    with pytest.raises(SystemExit) as e:
        R.cmd_train(train.config(), SimpleNamespace(extra=[]))
    took = time.monotonic() - t0
    assert e.value.code == 128 + signal.SIGTERM
    # well inside Modal's 30 s between SIGTERM and SIGKILL, even when prime-rl needs the SIGKILL
    assert took < 1.5 + R.SIGNAL_GRACE_S + 8, f"took {took:.1f} s"
    assert R.live_desktops(train.ledger) == []
    assert len(gw.deleted) >= 5
    # prime-rl's group is gone: nothing opens desktops any more
    lines = len(train.ledger.read_text().splitlines())
    time.sleep(0.5)
    assert len(train.ledger.read_text().splitlines()) == lines
    # the trainer run is left open, so a retry after a preemption goes on
    assert not any(c["path"].endswith("/close") for c in gw.calls)
    err = capsys.readouterr()
    assert "ERROR [drums_rl] SIGTERM" in err.err and TOKEN not in err.out + err.err
    assert signal.getsignal(signal.SIGTERM) == before          # the handlers were put back


def test_a_clean_stop_closes_the_desktops_and_the_run(train, gw):
    def cancel_soon():
        time.sleep(1.5)
        gw.console = (200, {"id": RUN_ID, "status": "cancelled", "status_reason": "cancelled by a member"})
    threading.Thread(target=cancel_soon, daemon=True).start()
    rc = R.cmd_train(train.config(), SimpleNamespace(extra=[]))
    assert rc == 0
    assert R.live_desktops(train.ledger) == [] and len(gw.deleted) >= 5
    close = [c for c in gw.calls if c["path"].endswith("/close")]
    assert len(close) == 1 and close[0]["body"]["status"] == "cancelled"
    # the desktops were closed before the run: a member watching the console sees them go first
    first_close = gw.calls.index(close[0])
    assert all(gw.calls.index(c) < first_close for c in gw.calls if c["method"] == "DELETE")


def test_prime_rl_ending_by_itself_leaves_no_desktop(train, gw, monkeypatch):
    monkeypatch.setenv("FAKE_RL_EXIT", "1")
    assert R.cmd_train(train.config(), SimpleNamespace(extra=[])) == 0
    assert R.live_desktops(train.ledger) == [] and gw.deleted


def test_a_new_attempt_first_closes_what_an_earlier_one_left(train, gw, monkeypatch):
    train.run_dir.mkdir(parents=True)
    _write(train.ledger, ("open", "left_1"), ("open", "left_2"), ("open", "left_3"), ("close", "left_2"))
    monkeypatch.setenv("FAKE_RL_EXIT", "0.2")
    R.cmd_train(train.config(), SimpleNamespace(extra=[]))
    assert gw.deleted[:2] == ["left_1", "left_3"] or sorted(gw.deleted[:2]) == ["left_1", "left_3"]
    first_delete = next(i for i, c in enumerate(gw.calls) if c["method"] == "DELETE")
    first_open = next(i for i, c in enumerate(gw.calls) if c["path"] == "/v1/runs")
    assert first_delete > first_open           # after the run is opened (preflight), before prime-rl starts


# ---- the trainer run: release_after_s, the liveness heartbeat, a lost run --------------------------------------------------

def test_the_run_is_opened_with_release_after_s_and_kept_alive(train, gw, monkeypatch):
    monkeypatch.setenv("FAKE_RL_EXIT", "2")
    R.cmd_train(train.config(release_after_s=60), SimpleNamespace(extra=[]))
    opened = [c for c in gw.calls if c["path"] == "/v1/runs"]
    assert opened[0]["body"]["release_after_s"] == 60
    rep = R.Reporter(train.config(release_after_s=60), train.run_dir, train.run_dir / "r.jsonl")
    assert rep.alive_every_s == 10.0
    assert R.Reporter(train.config(release_after_s=0), train.run_dir, train.run_dir / "r.jsonl").alive_every_s == 0.0
    assert R.Reporter(train.config(), train.run_dir, train.run_dir / "r.jsonl").release_after_s == R.RELEASE_AFTER_S


def test_the_liveness_heartbeat_is_small_and_frequent(train, gw):
    rep = R.Reporter(train.config(release_after_s=60), train.run_dir, train.run_dir / "r.jsonl")
    rep.alive_every_s = 0.1
    rep.every_s = 3600                           # the progress loop stays quiet
    with rep:
        time.sleep(0.75)
    patches = [c for c in gw.calls if c["method"] == "PATCH"]
    assert len(patches) >= 4 and all(c["body"] == {} for c in patches)


def test_release_after_s_zero_sends_nothing_new(train, gw):
    with R.Reporter(train.config(release_after_s=0), train.run_dir, train.run_dir / "r.jsonl"):
        pass
    assert "release_after_s" not in [c for c in gw.calls if c["path"] == "/v1/runs"][0]["body"]


def test_a_retry_whose_run_was_marked_lost_opens_a_new_one(train, gw):
    gw.runs[f"drums-rl-{RUN_ID}"] = {"object": "trainer_run", "id": "trun-lost-0001", "status": "lost", "label": "run-5b1e0c7d"}
    with R.Reporter(train.config(), train.run_dir, train.run_dir / "r.jsonl") as rep:
        assert rep.id != "trun-lost-0001"
    keys = [c["key"] for c in gw.calls if c["path"] == "/v1/runs"]
    assert keys == [f"drums-rl-{RUN_ID}", f"drums-rl-{RUN_ID}-after-trun-los"]
    # a retry of that attempt finds the same new run (the key chain is deterministic)
    with R.Reporter(train.config(), train.run_dir, train.run_dir / "r.jsonl") as again:
        assert again.id == rep.id
