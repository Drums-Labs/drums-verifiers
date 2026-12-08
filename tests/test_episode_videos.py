"""Episode videos: sampled rollouts keep small WebP frames (drums_verifiers/episodes.py), and the runner
(templates/common/drums_rl.py Reporter) uploads the best, median and worst of each step's sample to the console run and
deletes the rest. Checked against a local HTTP server standing in for the console. Offline: no GPU, no Modal, no host."""
import base64
import importlib.util
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "templates"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load("drums_rl_episodes", TEMPLATES / "common" / "drums_rl.py")
E = _load("drums_episodes_under_test", ROOT / "src" / "drums_verifiers" / "episodes.py")

RUN_ID = "0f6c3a52-8d1e-4b7a-9c2d-1e2f3a4b5c6d"
TOKEN = "drums_sk_test_never_printed"


def png(w: int = 1920, h: int = 1080, shade: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (shade, shade + 20, shade + 40)).save(buf, format="PNG")
    return buf.getvalue()


# --- the writer side --------------------------------------------------------------------------------------------------

def test_sampling_is_the_same_in_every_process_and_follows_the_rate():
    ids = [f"env-{i}" for i in range(4000)]
    picked = [i for i in ids if E.sampled(i, 0.06)]
    assert picked == [i for i in ids if E.sampled(i, 0.06)]
    assert 0.04 < len(picked) / len(ids) < 0.08
    assert not E.sampled("env-1", 0) and E.sampled("env-1", 1)
    assert E.sample_rate({"DRUMS_EPISODE_SAMPLE": "0.5"}) == 0.5
    assert E.sample_rate({"DRUMS_EPISODE_SAMPLE": "nonsense"}) == E.DEFAULT_SAMPLE
    assert E.sample_rate({"DRUMS_EPISODE_SAMPLE": "7"}) == 1.0


def test_frames_are_webp_at_most_960_wide(tmp_path):
    rec = E.FrameRecorder.for_env("env-a", root=tmp_path, rate=1.0)
    assert rec is not None
    assert rec.write_frame(png(), None)
    assert rec.write_frame(png(shade=10), {"type": "click(10, 20)"})
    files = sorted((tmp_path / "env-a").glob("*.webp"))
    assert [f.name for f in files] == ["000.webp", "001.webp"]
    im = Image.open(files[0])
    assert im.format == "WEBP" and im.size == (960, 540)
    assert json.loads((tmp_path / "env-a" / "001.json").read_text())["action"] == {"type": "click(10, 20)"}
    assert rec.finish({"task": "osw-1", "reward": 1.0})
    assert json.loads((tmp_path / "env-a" / "meta.json").read_text())["env"] == "env-a"


def test_off_unless_the_runner_set_a_directory(tmp_path, monkeypatch):
    monkeypatch.delenv(E.FRAMES_ENV, raising=False)
    assert E.FrameRecorder.for_env("env-a", rate=1.0) is None
    monkeypatch.setenv(E.FRAMES_ENV, str(tmp_path))
    assert E.FrameRecorder.for_env("env-a", rate=1.0) is not None
    assert E.FrameRecorder.for_env("env-a", rate=0.0) is None


def test_the_console_turning_it_off_stops_every_write(tmp_path):
    rec = E.FrameRecorder.for_env("env-a", root=tmp_path, rate=1.0)
    (tmp_path / E.OFF_FILE).write_text("off")
    assert not rec.write_frame(png())
    assert not rec.finish({"reward": 1})
    assert E.FrameRecorder.for_env("env-b", root=tmp_path, rate=1.0) is None
    assert not (tmp_path / "env-a").exists()


@pytest.mark.parametrize("meta", [
    {"purpose": "app_login"},
    {"labels": {"purpose": "app_login", "app_account_id": "acc-1"}},
])
def test_an_app_login_desktop_is_never_recorded(tmp_path, meta):
    """A desktop that signs in to a customer's app (labels.purpose = app_login) never gets a recorder, whichever
    metadata map carries the label, so no frame of a login page can be written."""
    assert E.is_app_login(meta)
    assert E.FrameRecorder.for_env("env-login", meta, root=tmp_path, rate=1.0) is None
    assert E.FrameRecorder.for_env("env-login", None, {"id": "osw-1"}, meta, root=tmp_path, rate=1.0) is None
    assert not (tmp_path / "env-login").exists()
    # the episodes forked from the logged-in state are the customer's own task frames
    assert E.FrameRecorder.for_env("env-task", {"labels": {"app_login_state": "st-1"}}, root=tmp_path, rate=1.0) is not None


def test_a_recording_problem_never_raises(tmp_path):
    rec = E.FrameRecorder.for_env("env-a", root=tmp_path, rate=1.0)
    assert rec.write_frame(b"not a png") is False


# --- the runner side --------------------------------------------------------------------------------------------------

def episode(root: Path, env_id: str, reward, frames: int = 3, task: str = "osw-1") -> None:
    rec = E.FrameRecorder.for_env(env_id, root=root, rate=1.0)
    for i in range(frames):
        rec.write_frame(png(shade=20 * i), None if i == 0 else {"type": f"step {i}"})
    rec.finish({"episode_id": "ep", "task": task, "reward": reward, "valid": reward is not None})


def test_picks_best_worst_median_and_never_an_unscored_one(tmp_path):
    for i, r in enumerate([0.0, 1.0, 0.5, None, 0.25]):
        episode(tmp_path, f"env-{i}", r)
    eps = [R.read_episode(d) for d in sorted(tmp_path.iterdir())]
    picks = {p: e["meta"]["reward"] for p, e in R.pick_episodes(eps)}
    assert picks == {"best": 1.0, "worst": 0.0, "median": 0.25}
    assert R.pick_episodes([e for e in eps if e["meta"]["reward"] is None]) == []


def test_an_unfinished_episode_is_not_read(tmp_path):
    rec = E.FrameRecorder.for_env("env-a", root=tmp_path, rate=1.0)
    rec.write_frame(png())
    assert R.read_episode(tmp_path / "env-a") is None


def test_frames_are_thinned_evenly_to_fit():
    assert R.fit_frames([100] * 5, max_bytes=1000) == [0, 1, 2, 3, 4]
    keep = R.fit_frames([100] * 10, max_bytes=500)
    assert keep[0] == 0 and keep[-1] == 9 and len(keep) == 5
    assert R.fit_frames([100] * 200, max_bytes=10**9) == sorted({round(i * 199 / 119) for i in range(120)})
    assert R.fit_frames([5000], max_bytes=100) == []


def test_the_report_body_matches_what_the_console_takes(tmp_path):
    episode(tmp_path, "env-a", 1.0, frames=4)
    e = R.read_episode(tmp_path / "env-a")
    body = R.episode_body(7, "best", e, 9)
    assert body["step"] == 7 and body["pick"] == "best" and body["sampled"] == 9 and body["passed"] is True
    assert body["task"] == "osw-1" and body["episode_ref"] == "env-a"
    assert body["width"] == 960 and body["height"] == 540 and body["frame_type"] == "image/webp"
    assert len(body["frames"]) == 4 and base64.b64decode(body["frames"][0])[8:12] == b"WEBP"
    assert [a["action"] for a in body["actions"]] == [{"type": "step 1"}, {"type": "step 2"}, {"type": "step 3"}]


class Console:
    """The console API: answers GET .../recording with `record`, and an episode report 200 or `codes` in turn."""

    def __init__(self, record: bool = True, codes: list[tuple[int, dict]] | None = None):
        self.calls: list[dict] = []
        self.record = record
        self.codes = list(codes or [])
        me = self

        class H(BaseHTTPRequestHandler):
            def _reply(self, code: int, body: dict):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                me.calls.append({"method": "GET", "path": self.path, "auth": self.headers.get("Authorization")})
                self._reply(200, {"record_episodes": me.record})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                me.calls.append({"method": "POST", "path": self.path, "body": body})
                code, out = me.codes.pop(0) if me.codes else (200, {"id": "e1", "created": True})
                self._reply(code, out)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DRUMS_RL_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("DRUMS_RL_WEIGHTS", str(tmp_path / "weights"))
    for k in ("DRUMS_URL", "DRUMS_TOKEN", "DRUMS_REPORT_URL", "DRUMS_REPORT_TOKEN", "DRUMS_TRAINING_RUN_ID", "DRUMS_RUN_ID",
              "DRUMS_EPISODE_FRAMES", "DRUMS_EPISODE_SAMPLE", "DRUMS_EPISODE_VIDEOS", "DRUMS_CONSOLE_API", "DRUMS_CONSOLE_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DRUMS_TOKEN", TOKEN)
    return tmp_path


def config(console_url: str) -> dict:
    c = R.load_config(TEMPLATES / "rl-config.toml")
    c["drums"] = {**c["drums"], "training_run_id": RUN_ID, "console_api": console_url + "/api/w/drums-labs/projects/osworld"}
    return c


def metrics(run_dir: Path, steps: list[int]) -> None:
    p = run_dir / R.TRAINER_METRICS
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps({"step": s, "train/agg/all/agent/reward/mean": 0.5}) + "\n" for s in steps))


def test_a_step_uploads_its_best_median_and_worst_then_deletes_every_frame(env):
    c = Console()
    try:
        run_dir = env / "runs" / "train-0f6c3a52"
        rep = R.Reporter(config(c.url), run_dir, run_dir / "rec.jsonl", every_s=3600)
        assert rep.start_episodes()
        root = Path(R.os.environ["DRUMS_EPISODE_FRAMES"])
        assert root == run_dir / "episodes" and R.os.environ["DRUMS_EPISODE_SAMPLE"] == "0.06"
        assert c.calls[0]["path"] == f"/api/w/drums-labs/projects/osworld/training-runs/{RUN_ID}/recording"
        assert c.calls[0]["auth"] == f"Bearer {TOKEN}"
        for i, r in enumerate([0.0, 1.0, 0.5, 0.25]):
            episode(root, f"env-{i}", r)
        assert rep.report_episodes() == 0              # no step logged yet: kept for later
        metrics(run_dir, [0])
        assert rep.report_episodes() == 3
        posts = [x for x in c.calls if x["method"] == "POST"]
        assert all(p["path"].endswith(f"/training-runs/{RUN_ID}/episodes") for p in posts)
        assert sorted((p["body"]["pick"], p["body"]["reward"]) for p in posts) == [("best", 1.0), ("median", 0.25), ("worst", 0.0)]
        assert {p["body"]["step"] for p in posts} == {0} and {p["body"]["sampled"] for p in posts} == {4}
        assert [d for d in root.iterdir() if d.is_dir()] == []
        assert rep.report_episodes() == 0              # the same step is not reported twice
    finally:
        R.os.environ.pop("DRUMS_EPISODE_FRAMES", None)
        R.os.environ.pop("DRUMS_EPISODE_SAMPLE", None)
        c.close()


def test_a_run_turned_off_on_the_console_records_nothing(env):
    c = Console(record=False)
    try:
        run_dir = env / "runs" / "train-off"
        rep = R.Reporter(config(c.url), run_dir, run_dir / "rec.jsonl", every_s=3600)
        assert not rep.start_episodes()
        assert "DRUMS_EPISODE_FRAMES" not in R.os.environ
        assert not (run_dir / "episodes").exists()
    finally:
        c.close()


def test_off_in_the_config_asks_nothing(env):
    c = Console()
    try:
        cfg = config(c.url)
        cfg["drums"]["episode_videos"] = False
        rep = R.Reporter(cfg, env / "runs" / "x", env / "runs" / "x" / "rec.jsonl", every_s=3600)
        assert not rep.start_episodes() and c.calls == []
    finally:
        c.close()


def test_recording_off_mid_run_stops_capture_and_deletes_the_frames(env):
    c = Console(codes=[(409, {"code": "invalid_state", "details": {"reason": "recording_off", "record_episodes": False}})])
    try:
        run_dir = env / "runs" / "train-stop"
        rep = R.Reporter(config(c.url), run_dir, run_dir / "rec.jsonl", every_s=3600)
        assert rep.start_episodes()
        root = run_dir / "episodes"
        episode(root, "env-1", 1.0)
        episode(root, "env-2", 0.0)
        metrics(run_dir, [0])
        assert rep.report_episodes() == 0
        assert (root / "OFF").exists() and not rep.episodes_on
        assert [d for d in root.iterdir() if d.is_dir()] == []
        assert E.FrameRecorder.for_env("env-3", root=root, rate=1.0) is None   # the env workers write nothing more
        assert len([x for x in c.calls if x["method"] == "POST"]) == 1
    finally:
        R.os.environ.pop("DRUMS_EPISODE_FRAMES", None)
        R.os.environ.pop("DRUMS_EPISODE_SAMPLE", None)
        c.close()


def test_the_token_is_never_printed(env, capsys):
    c = Console(codes=[(500, {})])
    try:
        run_dir = env / "runs" / "train-p"
        rep = R.Reporter(config(c.url), run_dir, run_dir / "rec.jsonl", every_s=3600)
        rep.start_episodes()
        episode(run_dir / "episodes", "env-1", 1.0)
        metrics(run_dir, [3])
        rep.report_episodes()
        assert TOKEN not in capsys.readouterr().out
    finally:
        R.os.environ.pop("DRUMS_EPISODE_FRAMES", None)
        R.os.environ.pop("DRUMS_EPISODE_SAMPLE", None)
        c.close()
