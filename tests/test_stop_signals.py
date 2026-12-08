"""Stop signals (run bef5b925, 2026-12-08): the console run reached its USD cap at 15:46:52Z, Drums cancelled it and
refused new desktops with 403 budget_exceeded, and the trainer kept 8 x H200 busy retrying episodes for 1 h 48 min.

The train command now treats those signals as the end of the run: a desktop create refused with a stop code, a console
run that is no longer running, a gateway heartbeat refused because the run has ended, and (the circuit breaker) N
creates in a row refused with any 4xx. It waits for a checkpoint being written, stops prime-rl, closes the trainer run
with the reason, logs at ERROR and returns normally, so Modal does not retry and the GPUs are released.

Checked end to end against a local HTTP server standing in for the gateway and the console, with a fake prime-rl child
process that creates desktops the way the env workers do and would otherwise retry for ten minutes. Offline: no GPU,
no Modal, no Drums host."""
import importlib.util
import json
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "templates"
spec = importlib.util.spec_from_file_location("drums_rl_stop", TEMPLATES / "common" / "drums_rl.py")
R = importlib.util.module_from_spec(spec)
sys.modules["drums_rl_stop"] = R
spec.loader.exec_module(R)

RUN_ID = "0f6c3a52-8d1e-4b7a-9c2d-1e2f3a4b5c6d"
TOKEN = "drums_sk_test_never_printed"
STEP_S = 30.0          # one optimizer step of the fake trainer; a real one on run 2 took 14 to 34 minutes


class Drums:
    """The gateway (/v1/runs, /v1/slots) and the console (/console/training-runs/<id>[/status]) on one port."""

    def __init__(self):
        self.calls: list[dict] = []
        self.slots = (201, {"id": "env_1"})
        self.heartbeat = (202, {"id": "trun_1", "status": "running", "buffered": True})
        self.console = (200, {"id": RUN_ID, "status": "running", "status_reason": None})
        self.status_route = True
        d = self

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
                d.calls.append({"method": self.command, "path": self.path, "body": body,
                                "auth": self.headers.get("Authorization")})
                p = self.path
                if self.command == "POST" and p == "/v1/runs":
                    return self._reply(201, {"object": "trainer_run", "id": "trun_1", "status": "running", "label": "run-trun1"})
                if self.command == "PATCH" and p == "/v1/runs/trun_1":
                    return self._reply(*d.heartbeat)
                if self.command == "POST" and p == "/v1/runs/trun_1/close":
                    return self._reply(200, {"id": "trun_1", "status": body.get("status")})
                if self.command == "POST" and p == "/v1/slots":
                    return self._reply(*d.slots)
                if self.command == "GET" and p == f"/console/training-runs/{RUN_ID}/status" and d.status_route:
                    return self._reply(*d.console)
                if self.command == "GET" and p == f"/console/training-runs/{RUN_ID}":
                    return self._reply(*d.console)
                if self.command == "GET" and p.startswith(f"/console/training-runs/{RUN_ID}/recording"):
                    return self._reply(200, {"record_episodes": False})
                return self._reply(404, {"code": "not_found", "error": "no such route"})

            do_POST = do_PATCH = do_GET = _handle

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def count(self, method, path):
        return sum(1 for c in self.calls if c["method"] == method and c["path"] == path)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


# prime-rl's stand-in: its env workers ask for a desktop per episode and write the record row DrumsEnv writes for an
# episode whose create was refused (`refused` only when `modern`: older drums-verifiers images write the error text only).
# It writes step_1, finishes saving it a second later, then would keep sampling episodes for 600 s.
FAKE_RL = textwrap.dedent('''
    import json, os, sys, time, urllib.error, urllib.request
    from pathlib import Path
    run_dir = Path(os.environ["DRUMS_STOP_FILE"]).parent
    record = run_dir / "drums-record.jsonl"
    modern = os.environ.get("FAKE_RL_MODERN") == "1"
    step = run_dir / "checkpoints" / "step_1" / "trainer"
    step.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while time.time() - t0 < 600:
        if time.time() - t0 > 1.0 and not (step / ".metadata").exists():
            (step / ".metadata").write_text("")
        req = urllib.request.Request(os.environ["DRUMS_URL"] + "/v1/slots", data=b"{}", method="POST",
                                     headers={"Authorization": "Bearer " + os.environ["DRUMS_TOKEN"]})
        row = {"t": time.time(), "task": "t1", "reward": None}
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                row.update(env="env_1", reward=0.0, ok=True)
        except urllib.error.HTTPError as e:
            body = json.loads(e.read() or b"{}")
            row.update(episode_failed="create", env_create_failed=True, ok=False,
                       error=f"DrumsError: server HTTP {e.code}: {body.get('error')}")
            if modern:
                row["refused"] = {"status": e.code, "code": body.get("code")}
        with open(record, "a") as f:
            f.write(json.dumps(row) + "\\n")
        time.sleep(0.05)
    sys.exit(0)
''')


@pytest.fixture
def drums():
    d = Drums()
    yield d
    d.close()


@pytest.fixture
def train(tmp_path, monkeypatch, drums):
    """cmd_train with prime-rl replaced by FAKE_RL; returns a function that runs it and says how long it took."""
    monkeypatch.setenv("DRUMS_RL_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("DRUMS_RL_WEIGHTS", str(tmp_path / "weights"))
    monkeypatch.delenv("DRUMS_RL_PLATFORM", raising=False)
    for k in ("DRUMS_REPORT_URL", "DRUMS_REPORT_TOKEN", "DRUMS_CONSOLE_TOKEN", "DRUMS_CONSOLE_API", "DRUMS_TRAINING_RUN_ID",
              "DRUMS_RUN_ID", "DRUMS_RUN_LABEL", "DRUMS_STOP_FILE", "DRUMS_EPISODE_FRAMES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DRUMS_URL", drums.url)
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

    def run(modern=True, console_poll_s=0.2):
        monkeypatch.setenv("FAKE_RL_MODERN", "1" if modern else "0")
        c = R.load_config(TEMPLATES / "rl-config.toml")
        c["drums"] = {**c["drums"], "training_run_id": RUN_ID, "console_api": drums.url + "/console", "episode_videos": False}
        c["run"] = {**c["run"], "stop_watch_s": 0.1, "console_poll_s": console_poll_s, "stop_grace_s": 10}
        t0 = time.monotonic()
        rc = R.cmd_train(c, SimpleNamespace(extra=[]))
        return rc, time.monotonic() - t0, tmp_path / "runs" / c["run"]["name"]
    return run


def closed(drums) -> dict:
    close = [c for c in drums.calls if c["path"] == "/v1/runs/trun_1/close"]
    assert len(close) == 1, [c["path"] for c in drums.calls]
    return close[0]["body"]


@pytest.mark.parametrize("modern", [True, False], ids=["refused-field", "older-image-error-text"])
def test_a_403_budget_exceeded_stops_the_run_within_one_step(train, drums, capsys, modern):
    drums.slots = (403, {"code": "budget_exceeded", "error": "this training run reached its spend cap of $1.00"})
    rc, took, run_dir = train(modern=modern, console_poll_s=3600)
    assert rc == 0                                       # returns normally: Modal does not retry, the GPUs are released
    assert took < STEP_S, f"took {took:.1f} s"
    body = closed(drums)
    stopped = json.loads((run_dir / "STOPPED").read_text())
    if modern:
        assert body["status"] == "cancelled" and "budget_exceeded" in body["reason"]
    else:
        # an older drums-verifiers image writes only "server HTTP 403: ...": the circuit breaker still stops it
        assert body["status"] == "failed" and "8 desktop creates in a row were refused" in body["reason"]
    assert body["reason"] == stopped["reason"][:500]
    creates = drums.count("POST", "/v1/slots")
    time.sleep(0.5)
    assert drums.count("POST", "/v1/slots") == creates   # prime-rl's process group is gone: nothing asks any more
    assert stopped["last"].endswith("step_1")            # the checkpoint being written was waited for
    err = capsys.readouterr()
    assert "ERROR [drums_rl] stopping the run" in err.err and TOKEN not in err.out + err.err


def test_a_cancelled_console_run_stops_the_run_within_one_step(train, drums, capsys):
    def cancel_soon():
        time.sleep(1.5)
        drums.console = (200, {"id": RUN_ID, "status": "cancelled",
                               "status_reason": "Stopped at its spend cap: the Drums desktops of this run reached $1.00 of its $1.00 limit."})
    threading.Thread(target=cancel_soon, daemon=True).start()
    rc, took, run_dir = train()
    assert rc == 0 and took < STEP_S
    body = closed(drums)
    assert body["status"] == "cancelled" and body["reason"].startswith("the Drums console run is cancelled: Stopped at its spend cap")
    assert any(c["path"] == f"/console/training-runs/{RUN_ID}/status" and c["auth"] == f"Bearer {TOKEN}" for c in drums.calls)
    assert "ERROR [drums_rl]" in capsys.readouterr().err


def test_an_older_console_is_read_through_the_run_itself(train, drums):
    drums.status_route = False
    drums.console = (200, {"id": RUN_ID, "status": "cancelled", "status_reason": "cancelled by a member"})
    rc, took, run_dir = train()
    assert rc == 0 and took < STEP_S
    assert any(c["path"] == f"/console/training-runs/{RUN_ID}" for c in drums.calls)
    assert closed(drums)["reason"] == "the Drums console run is cancelled: cancelled by a member"


def test_a_console_run_that_already_ended_does_not_start(train, drums, capsys):
    drums.console = (200, {"id": RUN_ID, "status": "cancelled", "status_reason": "Stopped at its spend cap"})
    rc, took, run_dir = train()
    assert rc == 0 and took < 5
    assert drums.count("POST", "/v1/slots") == 0         # prime-rl was never started (a Modal retry after the cap)
    assert closed(drums)["status"] == "cancelled"
    assert "ERROR [drums_rl] not starting: the Drums console run is cancelled" in capsys.readouterr().err


def test_the_circuit_breaker_stops_after_n_refused_creates_in_a_row(train, drums):
    drums.slots = (403, {"code": "forbidden", "error": "this API key does not have the scope computers:write"})
    rc, took, run_dir = train(console_poll_s=3600)
    assert rc == 0 and took < STEP_S
    body = closed(drums)
    assert body["status"] == "failed" and "8 desktop creates in a row were refused (last: HTTP 403 forbidden" in body["reason"]


def test_a_heartbeat_refused_because_the_run_ended_stops_the_run(tmp_path, monkeypatch, drums):
    monkeypatch.setenv("DRUMS_URL", drums.url)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    monkeypatch.setenv("DRUMS_RL_RUNS", str(tmp_path / "runs"))
    drums.heartbeat = (409, {"code": "invalid_state", "error": "this run has ended (cancelled)", "details": {"status": "cancelled"}})
    c = R.load_config(TEMPLATES / "rl-config.toml")
    c["drums"] = {**c["drums"], "training_run_id": RUN_ID, "episode_videos": False}
    run_dir = tmp_path / "runs" / "train"
    with R.Reporter(c, run_dir, run_dir / "rec.jsonl", every_s=0.05) as rep:
        deadline = time.time() + 5
        while rep.ended is None and time.time() < deadline:
            time.sleep(0.02)
        watch = R.StopWatch(c, run_dir, run_dir / "rec.jsonl", rep)
        assert watch.check() == "the gateway answered the heartbeat with 409 invalid_state: the trainer run is cancelled"


def test_a_stop_file_from_the_env_workers_is_read(tmp_path):
    c = R.load_config(TEMPLATES / "rl-config.toml")
    run_dir = tmp_path / "train"
    with R.StopWatch(c, run_dir, run_dir / "rec.jsonl", every_s=3600) as w:
        assert w.check() is None
        (run_dir / R.STOP_FILE).write_text(json.dumps({"reason": "Drums refused a desktop for this run (HTTP 402 credits_required)",
                                                       "stop_code": True}))
        assert w.check().startswith("Drums refused a desktop") and w.status == "cancelled"


def test_create_refusal_reads_both_record_shapes():
    assert R.create_refusal({"episode_failed": "create", "refused": {"status": 403, "code": "budget_exceeded"}}) == (403, "budget_exceeded")
    assert R.create_refusal({"episode_failed": "create", "error": "DrumsError: server HTTP 402: add credits"}) == (402, None)
    assert R.create_refusal({"episode_failed": "fork", "error": "DrumsError: server HTTP 403: x"}) == (403, None)
    assert R.create_refusal({"episode_failed": "create", "error": "Overloaded: server HTTP 429: busy"}) is None
    assert R.create_refusal({"episode_failed": "play", "error": "DrumsError: server HTTP 403: x"}) is None
    assert R.create_refusal({"reward": 1.0}) is None
