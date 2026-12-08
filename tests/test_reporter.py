"""templates/common/drums_rl.py Reporter: a train run started from the Drums console opens a gateway trainer run with the
console run's id, heartbeats step and mean reward, and closes it when the train command ends cleanly. Checked against a
local HTTP server standing in for the gateway. Offline: no GPU, no Modal, no Drums host."""
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "templates"
spec = importlib.util.spec_from_file_location("drums_rl_reporter", TEMPLATES / "common" / "drums_rl.py")
R = importlib.util.module_from_spec(spec)
sys.modules["drums_rl_reporter"] = R
spec.loader.exec_module(R)

RUN_ID = "0f6c3a52-8d1e-4b7a-9c2d-1e2f3a4b5c6d"
TOKEN = "drums_sk_test_never_printed"


class Gateway:
    """Records every call; answers the open with a trainer run id, or with `fail` as the status of every call."""

    def __init__(self, fail: int | None = None):
        self.calls: list[dict] = []
        self.fail = fail
        gw = self

        class H(BaseHTTPRequestHandler):
            def _handle(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                gw.calls.append({"method": self.command, "path": self.path, "headers": dict(self.headers), "body": body})
                if gw.fail:
                    self.send_response(gw.fail)
                    self.end_headers()
                    return
                if self.command == "POST" and self.path == "/v1/runs":
                    code, out = 201, {"object": "trainer_run", "id": "trun_1", "status": "running", "label": "run-trun1"}
                elif self.command == "PATCH":
                    code, out = 202, {"id": "trun_1", "status": "running", "buffered": True}
                else:
                    code, out = 200, {"id": "trun_1", "status": body.get("status")}
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = do_PATCH = _handle

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def gateway():
    g = Gateway()
    yield g
    g.close()


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DRUMS_RL_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("DRUMS_RL_WEIGHTS", str(tmp_path / "weights"))
    for k in ("DRUMS_URL", "DRUMS_TOKEN", "DRUMS_REPORT_URL", "DRUMS_REPORT_TOKEN", "DRUMS_TRAINING_RUN_ID", "DRUMS_RUN_ID", "DRUMS_RUN_LABEL"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def config(run_id: str = RUN_ID) -> dict:
    c = R.load_config(TEMPLATES / "rl-config.toml")
    c["drums"] = {**c["drums"], "training_run_id": run_id}
    return c


def checkpoint(run_dir: Path, step: int, complete: bool = True) -> None:
    d = run_dir / "checkpoints" / f"step_{step}"
    (d / "trainer").mkdir(parents=True)
    if complete:
        (d / "trainer" / ".metadata").write_text("")


def records(path: Path, rewards: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"task": f"t{i}", "reward": r}) + "\n" for i, r in enumerate(rewards)))


def test_off_without_a_training_run_id_or_a_url_or_a_token(env, gateway, monkeypatch):
    run_dir = env / "runs" / "train"
    monkeypatch.setenv("DRUMS_URL", gateway.url)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    with R.Reporter(config(run_id=""), run_dir, run_dir / "rec.jsonl") as rep:
        rep.close("completed", "done")
    assert rep.id is None and gateway.calls == []
    monkeypatch.delenv("DRUMS_TOKEN")
    with R.Reporter(config(), run_dir, run_dir / "rec.jsonl") as rep:
        rep.close("completed", "done")
    assert rep.id is None and gateway.calls == []


def test_progress_is_the_last_complete_checkpoint_and_the_mean_reward(env):
    run_dir = env / "runs" / "train"
    rep = R.Reporter(config(), run_dir, run_dir / "rec.jsonl")
    assert rep.progress() == {"step": 0, "rollouts_total": 0}
    checkpoint(run_dir, 2)
    checkpoint(run_dir, 3)
    checkpoint(run_dir, 4, complete=False)          # a step the trainer has not finished saving is not reported
    records(run_dir / "rec.jsonl", [1.0, 0.0, None, 0.5])
    # step 3 was first seen with 4 rollouts already scored: they belong to earlier steps, none to step 3 yet
    assert rep.progress() == {"step": 3, "rollouts_total": 4, "steps": [{"step": 3, "reward_mean": 0.5, "rollouts": 0, "desktops_provisioned": 128}]}


def test_open_heartbeat_close_against_the_gateway(env, gateway, monkeypatch):
    monkeypatch.setenv("DRUMS_URL", gateway.url + "/")
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    run_dir = env / "runs" / "train"
    checkpoint(run_dir, 1)
    records(run_dir / "rec.jsonl", [1.0, 0.0])
    with R.Reporter(config(), run_dir, run_dir / "rec.jsonl", every_s=0.05) as rep:
        assert rep.id == "trun_1"
        for _ in range(100):
            if any(c["method"] == "PATCH" for c in gateway.calls):
                break
            threading.Event().wait(0.02)
        rep.close("completed", "budget reached: 10.00 of 10.00 USD")
    opened, *rest = gateway.calls
    assert opened["method"] == "POST" and opened["path"] == "/v1/runs"
    assert opened["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert opened["headers"]["Idempotency-Key"] == f"drums-rl-{RUN_ID}"      # a retried container gets the same run back
    b = opened["body"]
    assert b["kind"] == "training" and b["training_run_id"] == RUN_ID and b["model"] == "Qwen/Qwen3.5-27B"
    assert b["total_steps"] == 64 and b["desktops_provisioned"] == 128 and len(b["name"]) <= 120
    beat = next(c for c in rest if c["method"] == "PATCH")
    assert beat["path"] == "/v1/runs/trun_1" and beat["body"]["step"] == 1
    assert beat["body"]["steps"] == [{"step": 1, "reward_mean": 0.5, "rollouts": 2, "desktops_provisioned": 128}]
    closed = rest[-1]
    assert closed["method"] == "POST" and closed["path"] == "/v1/runs/trun_1/close"
    assert closed["body"]["status"] == "completed" and closed["body"]["reason"].startswith("budget reached")
    assert closed["body"]["step"] == 1
    n = len(gateway.calls)
    threading.Event().wait(0.2)
    assert len(gateway.calls) == n                   # no heartbeat after the close


def test_report_url_and_token_override_the_desktop_ones(env, gateway, monkeypatch):
    monkeypatch.setenv("DRUMS_URL", "http://127.0.0.1:9")          # e.g. a drumsd host reached directly
    monkeypatch.setenv("DRUMS_TOKEN", "drumsd-token")
    monkeypatch.setenv("DRUMS_REPORT_URL", gateway.url)
    monkeypatch.setenv("DRUMS_REPORT_TOKEN", TOKEN)
    run_dir = env / "runs" / "train"
    with R.Reporter(config(), run_dir, run_dir / "rec.jsonl", every_s=3600) as rep:
        rep.close("completed", "done")
    assert [c["method"] for c in gateway.calls] == ["POST", "POST"]
    assert all(c["headers"]["Authorization"] == f"Bearer {TOKEN}" for c in gateway.calls)


@pytest.mark.parametrize("fail", [409, 500, None])
def test_a_reporting_failure_never_stops_training_or_prints_the_token(env, monkeypatch, capsys, fail):
    g = Gateway(fail=fail)
    try:
        monkeypatch.setenv("DRUMS_URL", g.url if fail else "http://127.0.0.1:9")   # None: nothing listens there
        monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
        run_dir = env / "runs" / "train"
        with R.Reporter(config(), run_dir, run_dir / "rec.jsonl", every_s=3600) as rep:
            rep.close("completed", "done")
        assert rep.id is None
        out = capsys.readouterr().out
        assert "report POST runs" in out and TOKEN not in out
    finally:
        g.close()


def _train_env(env, monkeypatch, gateway):
    monkeypatch.setenv("DRUMS_URL", gateway.url)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    split = env / "runs" / "tasks" / "train"
    split.mkdir(parents=True)
    (split / "tasks.jsonl").write_text(json.dumps({"id": "t1", "instruction": "x", "config": [], "evaluator": {}}) + "\n")
    monkeypatch.setattr(R, "check_harness", lambda text: None)


def test_cmd_train_closes_with_the_budget_reason(env, gateway, monkeypatch):
    _train_env(env, monkeypatch, gateway)
    c = config()

    def fake_train(cfg, a, run_dir, p, rep=None):
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "STOPPED").write_text(json.dumps({"reason": "time budget reached: 2.00 of 2.00 h of train"}) + "\n")
        return 0
    monkeypatch.setattr(R, "_train", fake_train)
    assert R.cmd_train(c, SimpleNamespace(extra=[])) == 0
    closed = gateway.calls[-1]
    assert closed["path"] == "/v1/runs/trun_1/close" and closed["body"]["reason"].startswith("time budget reached")


def test_cmd_train_leaves_the_run_open_on_a_crash_so_the_retry_continues_it(env, gateway, monkeypatch):
    _train_env(env, monkeypatch, gateway)

    def crash(cfg, a, run_dir, p, rep=None):
        raise SystemExit("rl exited 1")
    monkeypatch.setattr(R, "_train", crash)
    with pytest.raises(SystemExit):
        R.cmd_train(config(), SimpleNamespace(extra=[]))
    assert [c["path"] for c in gateway.calls] == ["/v1/runs"]


def test_the_report_variables_reach_modal_download_and_docker():
    app = (TEMPLATES / "modal" / "app.py").read_text()
    dl = app[:app.index("def download")].rsplit("@app.function", 1)[1]      # the decorator of download
    assert "secrets=[drums_secret]" in dl                     # HF_TOKEN in the secret reaches a gated download
    run_sh = (TEMPLATES / "gpu-box" / "run.sh").read_text()
    assert "-e DRUMS_REPORT_URL" in run_sh and "-e DRUMS_REPORT_TOKEN" in run_sh


def _load_app(monkeypatch, config_path: Path):
    """templates/modal/app.py with a stand-in `modal` module: returns the stand-in, which recorded every decorator."""
    from unittest import mock
    fake = mock.MagicMock()
    fake.is_local.return_value = True
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setenv("DRUMS_RL_CONFIG", str(config_path))
    monkeypatch.setenv("DRUMS_RL_ALLOW_UNPINNED", "1")          # the example config's image pin is a placeholder
    s = importlib.util.spec_from_file_location("drums_modal_app", TEMPLATES / "modal" / "app.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return fake, m


@pytest.mark.parametrize("hours, timeout", [(8, int(8.5 * 3600)), (2.5, 3 * 3600), (0, 24 * 3600), (30, 24 * 3600)])
def test_modal_stops_a_train_attempt_shortly_after_the_hours_budget(tmp_path, monkeypatch, hours, timeout):
    text = (TEMPLATES / "rl-config.toml").read_text()
    assert "\nhours = 8\n" in text
    cfg = tmp_path / "rl-config.toml"
    cfg.write_text(text.replace("\nhours = 8\n", f"\nhours = {hours}\n"))
    fake, m = _load_app(monkeypatch, cfg)
    assert m.train_timeout_s(m.CFG) == timeout
    decorators = [c.kwargs for c in fake.App.return_value.function.call_args_list]
    train = next(k for k in decorators if isinstance(k.get("retries"), type(fake.Retries.return_value)) and k.get("gpu") == m.G["modal"])
    assert train["timeout"] == timeout
    download = decorators[0]
    assert download["secrets"] == [fake.Secret.from_name.return_value]   # HF_TOKEN in the secret reaches the download


# --- checkpoints to the console --------------------------------------------------------------------------------------

class Console(Gateway):
    """The console API: answers a checkpoint report 201, or `codes` in turn."""

    def __init__(self, codes: list[int] | None = None):
        super().__init__()
        self.codes = list(codes or [])
        gw = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                gw.calls.append({"method": "POST", "path": self.path, "headers": dict(self.headers), "body": body})
                code = gw.codes.pop(0) if gw.codes else 201
                data = json.dumps({"id": "c1", "step": body.get("step")} if code < 300 else {"message": "no"}).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server.shutdown()
        self.server.server_close()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_complete_checkpoints_reach_the_console_once_with_where_they_are(env, monkeypatch):
    c = Console()
    try:
        monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
        monkeypatch.setenv("DRUMS_RL_PLATFORM", "modal")
        cfg_ = config()
        cfg_["drums"]["console_api"] = c.url + "/api/w/drums-labs/projects/osworld/"
        run_dir = env / "runs" / "train-0f6c3a52"
        checkpoint(run_dir, 1)
        checkpoint(run_dir, 2, complete=False)
        records(run_dir / "rec.jsonl", [1.0, 0.0])
        rep = R.Reporter(cfg_, run_dir, run_dir / "rec.jsonl")
        assert rep.report_checkpoints() == [1]
        (run_dir / "checkpoints" / "step_2" / "trainer" / ".metadata").write_text("")
        assert rep.report_checkpoints() == [2]
        assert rep.report_checkpoints() == []                       # each step once
        first = c.calls[0]
        assert first["path"] == f"/api/w/drums-labs/projects/osworld/training-runs/{RUN_ID}/checkpoints"
        assert first["headers"]["Authorization"] == f"Bearer {TOKEN}"
        assert first["body"] == {"step": 1, "artifact_uri": "modal://drums-rl-runs/train-0f6c3a52/checkpoints/step_1",
                                 "metrics": {"reward_mean": 0.5}}
    finally:
        c.close()


def test_a_refused_checkpoint_is_not_retried_and_a_failing_one_three_times(env, monkeypatch, capsys):
    c = Console(codes=[409, 503, 503, 503])
    try:
        monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
        monkeypatch.setenv("DRUMS_RL_ARTIFACT_PREFIX", "file://gpu-1/data/drums-rl/runs")
        cfg_ = config()
        cfg_["drums"]["console_api"] = c.url
        run_dir = env / "runs" / "train"
        checkpoint(run_dir, 1)
        checkpoint(run_dir, 2)
        rep = R.Reporter(cfg_, run_dir, run_dir / "rec.jsonl")
        for _ in range(5):
            rep.report_checkpoints()
        steps = [x["body"]["step"] for x in c.calls]
        assert steps == [1, 2, 2, 2]                               # 409 once; 503 three times, then given up
        assert c.calls[1]["body"]["artifact_uri"] == "file://gpu-1/data/drums-rl/runs/train/checkpoints/step_2"
        assert TOKEN not in capsys.readouterr().out
    finally:
        c.close()


def test_no_console_api_no_checkpoint_calls(env, monkeypatch):
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    run_dir = env / "runs" / "train"
    checkpoint(run_dir, 1)
    assert R.Reporter(config(), run_dir, run_dir / "rec.jsonl").report_checkpoints() == []


def test_close_reports_the_last_checkpoint_before_the_run_ends(env, gateway, monkeypatch):
    c = Console()
    try:
        monkeypatch.setenv("DRUMS_URL", gateway.url)
        monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
        cfg_ = config()
        cfg_["drums"]["console_api"] = c.url
        run_dir = env / "runs" / "train"
        with R.Reporter(cfg_, run_dir, run_dir / "rec.jsonl", every_s=3600) as rep:
            checkpoint(run_dir, 4)
            rep.close("completed", "done")
        assert [x["body"]["step"] for x in c.calls] == [4]
        assert gateway.calls[-1]["path"] == "/v1/runs/trun_1/close"
    finally:
        c.close()


# ---- the run's desktops carry the run ---------------------------------------------------------------------------------

def test_the_env_workers_learn_the_run_so_their_desktops_carry_it(env, gateway, monkeypatch):
    """prime-rl's env workers are child processes: drums_rl puts the gateway run in their environment, and
    drums_verifiers.sdk sends it on every desktop create, so the gateway labels those desktops with the run."""
    monkeypatch.setenv("DRUMS_URL", gateway.url + "/")
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    run_dir = env / "runs" / "train"
    with R.Reporter(config(), run_dir, run_dir / "rec.jsonl", every_s=60) as rep:
        assert rep.id == "trun_1"
        assert R.os.environ["DRUMS_RUN_ID"] == "trun_1" and R.os.environ["DRUMS_RUN_LABEL"] == "run-trun1"
        assert R.child_env()["DRUMS_RUN_ID"] == "trun_1"           # what run_stoppable hands prime-rl
        rep.close("completed", "done")
    assert "DRUMS_RUN_ID" not in R.os.environ and "DRUMS_RUN_LABEL" not in R.os.environ


def test_a_run_reported_to_another_gateway_does_not_tag_these_desktops(env, gateway, monkeypatch):
    monkeypatch.setenv("DRUMS_URL", "http://127.0.0.1:7070")      # desktops from a drumsd host
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    monkeypatch.setenv("DRUMS_REPORT_URL", gateway.url)
    run_dir = env / "runs" / "train"
    with R.Reporter(config(), run_dir, run_dir / "rec.jsonl", every_s=60) as rep:
        assert rep.id == "trun_1"
        assert "DRUMS_RUN_ID" not in R.os.environ


def test_sdk_creates_send_the_run_headers_and_nothing_else_changes():
    path = Path(__file__).resolve().parents[1] / "src" / "drums_verifiers" / "sdk.py"     # this checkout's, not an installed copy
    spec = importlib.util.spec_from_file_location("drums_verifiers_sdk_under_test", path)
    sdk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sdk)

    assert sdk.run_headers({}) == {}
    h = sdk.run_headers({"DRUMS_RUN_ID": "f41afec2-b592-4f6b-bfe9-a5b2f63922f2", "DRUMS_RUN_LABEL": "run-f41afec2"})
    assert h == {"X-Drums-Run-Id": "f41afec2-b592-4f6b-bfe9-a5b2f63922f2", "X-Drums-Run-Label": "run-f41afec2"}

    class Fake:                                   # drums-sdk 0.3.0's Client.call signature
        def __init__(self):
            self.calls = []

        def call(self, method, path, body=None, raw=False, timeout=None, headers=None):
            self.calls.append((method, path, headers))
            return {}

    c = sdk.tag_creates(Fake(), h)
    c.call("POST", "/v1/slots", {"checkpoint": "osworld-ubuntu"})
    c.call("POST", "/v1/slots", {}, headers={"X-Drums-Run-Label": "mine"})       # what the call names wins
    c.call("GET", "/v1/slots")
    c.call("POST", "/v1/slots/abc/step", {})
    assert c.calls[0] == ("POST", "/v1/slots", h)
    assert c.calls[1][2] == {**h, "X-Drums-Run-Label": "mine"}
    assert c.calls[2][2] is None and c.calls[3][2] is None
    plain = Fake()
    assert sdk.tag_creates(plain, {}) is plain and "call" not in vars(plain)


def test_each_step_row_counts_its_own_rollouts(env):
    run_dir = env / "runs" / "train"
    rep = R.Reporter(config(), run_dir, run_dir / "rec.jsonl")
    records(run_dir / "rec.jsonl", [1.0, 0.0, 1.0])
    first = rep.progress()                                    # step 0: every rollout so far is the pre-update batch
    assert first["step"] == 0 and first["steps"][0]["rollouts"] == 3 and first["steps"][0]["desktops_provisioned"] == 128
    checkpoint(run_dir, 1)
    later = rep.progress()                                    # step 1 just reached: none of its own yet
    assert later["step"] == 1 and later["steps"][0]["rollouts"] == 0 and later["rollouts_total"] == 3


# ---- prime-rl's own per-step figures ----------------------------------------------------------------------------------

def trainer_metrics(run_dir: Path, steps: dict, partial: bool = False) -> None:
    """prime-rl's file monitor, as run 0da0cf55 wrote it: step rows among many rows without a step."""
    p = run_dir / "monitors" / "file" / "metrics.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"concurrency/capacity": 32})]
    for n, (all_mean, trained_mean, attempts, no_signal) in steps.items():
        lines.append(json.dumps({"step": n, "time/step": 900.0}))
        lines.append(json.dumps({"step": n, "train/agg/all/agent/reward/mean": all_mean,
                                 "train/agg/effective/agent/reward/mean": trained_mean,
                                 "rollout/attempts": attempts, "rollout/no_signal": no_signal}))
    p.write_text("\n".join(lines) + "\n" + ('{"step": 9, "train/agg/al' if partial else ""))


def test_trainer_steps_reads_the_mean_over_all_episodes_and_the_zero_advantage_share(env):
    run_dir = env / "runs" / "train"
    assert R.trainer_steps(run_dir) == {}
    trainer_metrics(run_dir, {1: (0.2152777, 0.421875, 288, 160), 5: (0.6417525, 0.578125, 776, 648)}, partial=True)
    t = R.trainer_steps(run_dir)
    assert sorted(t) == [1, 5]                                  # the half-written line is skipped
    assert t[1] == {"reward_mean": 0.2152777, "reward_mean_trained": 0.421875, "rollouts": 288,
                    "zero_advantage_share": pytest.approx(160 / 288)}
    assert t[5]["zero_advantage_share"] == pytest.approx(0.835, abs=1e-3)


def test_heartbeats_send_each_trainer_step_once_with_its_own_figures(env, gateway, monkeypatch):
    monkeypatch.setenv("DRUMS_URL", gateway.url)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    run_dir = env / "runs" / "train"
    records(run_dir / "rec.jsonl", [1.0, 0.0, 1.0, 1.0])
    trainer_metrics(run_dir, {1: (0.25, 0.5, 288, 160)})
    with R.Reporter(config(), run_dir, run_dir / "rec.jsonl", every_s=60) as rep:
        rep._send("PATCH", f"/v1/runs/{rep.id}", rep.progress())
        trainer_metrics(run_dir, {1: (0.25, 0.5, 288, 160), 2: (0.375, 0.5, 352, 181)})
        rep._send("PATCH", f"/v1/runs/{rep.id}", rep.progress())
        rep._send("PATCH", f"/v1/runs/{rep.id}", rep.progress())
        rep.close("completed", "done")
    beats = [c["body"] for c in gateway.calls if c["method"] == "PATCH"]
    assert [[s["step"] for s in b.get("steps", [])] for b in beats] == [[1], [2], []]
    assert beats[0]["steps"][0] == {"step": 1, "reward_mean": 0.25, "zero_advantage_share": pytest.approx(160 / 288),
                                    "rollouts": 288, "desktops_provisioned": 128}
    assert beats[1]["last_reward_mean"] == 0.375 and beats[1]["last_zero_advantage_share"] == pytest.approx(181 / 352)
    assert "steps" not in gateway.calls[-1]["body"]               # the close re-sends nothing


def test_a_checkpoint_carries_its_own_steps_mean_reward_not_the_recent_traces(env, monkeypatch):
    c = Console()
    try:
        monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
        cfg_ = config()
        cfg_["drums"]["console_api"] = c.url
        run_dir = env / "runs" / "train"
        records(run_dir / "rec.jsonl", [0.0] * 10)                   # the newest traces: a different, later mix
        trainer_metrics(run_dir, {1: (0.215, 0.42, 288, 160), 2: (0.266, 0.55, 352, 181)})
        checkpoint(run_dir, 1)
        checkpoint(run_dir, 2)
        checkpoint(run_dir, 3)                                       # prime-rl has not logged step 3 yet
        rep = R.Reporter(cfg_, run_dir, run_dir / "rec.jsonl")
        assert rep.report_checkpoints() == [1, 2, 3]
        assert [x["body"]["metrics"] for x in c.calls] == [{"reward_mean": 0.215}, {"reward_mean": 0.266}, {}]
    finally:
        c.close()


# ---- side commands (scan, evaluate) carry the run's label -------------------------------------------------------------

def test_the_run_label_comes_from_the_console_run_or_the_config(env):
    assert R.run_label(config()) == "run-0f6c3a52"
    c = config()
    c["drums"]["run_label"] = "my-run"
    assert R.run_label(c) == "my-run"
    assert R.run_label(config(run_id="")) is None


def test_the_train_commands_gateway_run_opens_with_that_label(env, gateway, monkeypatch):
    monkeypatch.setenv("DRUMS_URL", gateway.url)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    run_dir = env / "runs" / "train"
    with R.Reporter(config(), run_dir, run_dir / "rec.jsonl", every_s=60) as rep:
        rep.close("completed", "done")
    opened = [c for c in gateway.calls if c["method"] == "POST" and c["path"] == "/v1/runs"]
    assert opened and opened[0]["body"]["label"] == "run-0f6c3a52"


def test_a_side_commands_desktops_carry_the_label_and_it_is_removed_after(env, gateway, monkeypatch):
    monkeypatch.setenv("DRUMS_URL", gateway.url)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    with R.side_command_label(config()):
        assert R.os.environ["DRUMS_RUN_LABEL"] == "run-0f6c3a52"
        assert R.child_env()["DRUMS_RUN_LABEL"] == "run-0f6c3a52"
    assert "DRUMS_RUN_LABEL" not in R.os.environ
    assert gateway.calls == []                       # no gateway run is opened by a side command


def test_no_label_without_a_run_or_for_desktops_from_another_host(env, gateway, monkeypatch):
    monkeypatch.setenv("DRUMS_URL", gateway.url)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    with R.side_command_label(config(run_id="")):
        assert "DRUMS_RUN_LABEL" not in R.os.environ
    monkeypatch.setenv("DRUMS_URL", "http://127.0.0.1:7070")
    monkeypatch.setenv("DRUMS_REPORT_URL", gateway.url)
    with R.side_command_label(config()):
        assert "DRUMS_RUN_LABEL" not in R.os.environ
