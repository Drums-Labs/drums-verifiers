"""templates/modal/serve.py: the vLLM endpoint of a self-hosted deployment. Loaded with a stand-in `modal` module:
what a deploy serves, the vLLM command (the recipe's parsers, no key on it), the Modal Server's scaling (min / max
replicas, target and max concurrency, scale to zero), `warm`, and `register` (waits until the endpoint answers, then reports it live to the console)."""
import importlib.util
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "templates"
DEP = "8a1f2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"


def load(monkeypatch, model="base", extra_cfg=""):
    fake = mock.MagicMock()
    fake.is_local.return_value = True
    monkeypatch.setitem(sys.modules, "modal", fake)
    cfg = TEMPLATES / "rl-config.toml"
    if extra_cfg:
        p = Path(monkeypatch._tmp) / "rl-config.toml"
        text = cfg.read_text()
        for line in extra_cfg.strip().splitlines():         # `key = value` lines replace those of [serve]
            k = line.split("=")[0].strip()
            head, tail = text.split("\n[serve]\n")
            tail = "\n".join(line if ln.split("=")[0].strip() == k else ln for ln in tail.splitlines())
            text = head + "\n[serve]\n" + tail + "\n"
        p.write_text(text)
        cfg = p
    monkeypatch.setenv("DRUMS_RL_CONFIG", str(cfg))
    monkeypatch.setenv("DRUMS_DEPLOYMENT_ID", DEP)
    monkeypatch.setenv("DRUMS_SERVE_MODEL", model)
    s = importlib.util.spec_from_file_location("drums_serve", TEMPLATES / "modal" / "serve.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return fake, m


@pytest.fixture(autouse=True)
def _tmp(tmp_path, monkeypatch):
    monkeypatch._tmp = tmp_path


def test_what_a_deploy_serves(monkeypatch):
    _, m = load(monkeypatch)
    assert m.S == {"deployment_id": DEP, "model": "base", "path": "Qwen/Qwen3.5-27B", "app": "drums-serve-8a1f2c3d"}
    s = m.serve_settings(m.CFG, {"DRUMS_DEPLOYMENT_ID": DEP, "DRUMS_SERVE_MODEL": "step_12"})
    assert s["path"] == "/runs/exports/train/step_12" and s["model"] == "step_12"
    for bad in ({"DRUMS_DEPLOYMENT_ID": "x"}, {"DRUMS_DEPLOYMENT_ID": DEP, "DRUMS_SERVE_MODEL": "../etc"},
                {"DRUMS_DEPLOYMENT_ID": DEP, "DRUMS_SERVE_MODEL": "step_x"}):
        with pytest.raises(SystemExit):
            m.serve_settings(m.CFG, bad)


def test_vllm_serves_with_the_recipe_parsers_and_no_key_on_the_command_line(monkeypatch):
    _, m = load(monkeypatch)
    cmd = m.vllm_command(m.CFG, m.S, 1)
    j = " ".join(cmd)
    assert cmd[:3] == ["/app/.venv/bin/vllm", "serve", "Qwen/Qwen3.5-27B"]
    for flag in ("--served-model-name " + DEP, "--tool-call-parser qwen3_coder", "--reasoning-parser qwen3",
                 "--enable-auto-tool-choice", "--max-model-len 32768", "--tensor-parallel-size 1",
                 "--revision " + m.CFG["model"]["revision"], "--middleware serve_auth.require_key"):
        assert flag in j
    assert "api-key" not in j and "--revision" not in " ".join(m.vllm_command(m.CFG, {**m.S, "model": "step_3", "path": "/runs/x"}, 1))
    # the record of the training recipe: the same parsers
    assert 'tool_call_parser = "qwen3_coder"' in (TEMPLATES / "common" / "eval-inference.toml").read_text()


def test_modal_server_scaling_settings(monkeypatch):
    fake, m = load(monkeypatch, extra_cfg='gpu = "H200:2"\nscaledown_min = 5\nmax_containers = 3\nmin_containers = 1\n'
                                         'target_concurrency = 12\nmax_concurrency = 48')
    kw = fake.App.return_value.server.call_args.kwargs
    assert kw["gpu"] == "H200:2" and kw["max_containers"] == 3 and kw["min_containers"] == 1
    assert kw["target_concurrency"] == 12 and kw["max_concurrency"] == 48 and kw["scaledown_window"] == 300
    # the key middleware guards every route; Modal's own proxy auth is off
    assert kw["unauthenticated"] is True and kw["port"] == 8000 and kw["startup_timeout"] >= 1800
    assert kw["env"]["DRUMS_SERVE_DEPLOYMENT_ID"] == DEP and kw["env"]["HF_HUB_OFFLINE"] == "1"
    fake.Secret.from_name.assert_called_with("drums-serve")
    fake.App.assert_called_with("drums-serve-8a1f2c3d")
    assert not fake.App.return_value.function.called, "a web function answers 303 after 150 s; the endpoint is a Server"
    assert m.GPUS == 2 and "--tensor-parallel-size 2" in " ".join(m.vllm_command(m.CFG, m.S, m.GPUS))
    assert "--max-num-seqs 48" in " ".join(m.vllm_command(m.CFG, m.S, m.GPUS))


def test_defaults_scale_to_zero_one_replica(monkeypatch):
    fake, _ = load(monkeypatch)
    kw = fake.App.return_value.server.call_args.kwargs
    assert kw["min_containers"] == 0 and kw["max_containers"] == 1 and kw["scaledown_window"] == 900


def test_warm_sets_min_containers_without_a_redeploy(monkeypatch):
    fake, m = load(monkeypatch, extra_cfg="max_containers = 2")
    assert m.warm(1) == 0
    fake.Server.from_name.assert_called_with("drums-serve-8a1f2c3d", "Serve")
    fake.Server.from_name.return_value.update_autoscaler.assert_called_with(min_containers=1)
    with pytest.raises(SystemExit):
        m.warm(3)


def test_local_health_waits_and_fails_when_vllm_exits(monkeypatch):
    _, m = load(monkeypatch)

    class Proc:
        returncode = 1

        def poll(self):
            return 1
    with pytest.raises(RuntimeError, match="exited"):
        m.wait_local_health(Proc(), deadline_s=5, sleep=lambda s: None)


def test_wait_ready_polls_until_vllm_answers(monkeypatch):
    _, m = load(monkeypatch)
    answers = iter([(0, None), (503, None), (200, {"data": []})])
    calls = []

    def http(method, url, key, body, timeout=30):
        calls.append((method, url, key))
        return next(answers)
    assert m.wait_ready("https://x.modal.run", "k", 60, http, sleep=lambda s: None)
    assert calls[-1] == ("GET", "https://x.modal.run/v1/models", "k") and len(calls) == 3


def test_register_reports_live_with_the_openai_base_url(monkeypatch):
    fake, m = load(monkeypatch)
    fake.Server.from_name.return_value.get_url.return_value = "https://org--drums-serve-8a1f2c3d-serve.us-east.modal.direct/"
    monkeypatch.setenv("DRUMS_CONSOLE_API", "https://console.drums.run/api/w/drums-labs/projects/osworld")
    monkeypatch.setenv("DRUMS_CONSOLE_TOKEN", "drums_sk_x")
    monkeypatch.setenv("DRUMS_SERVE_KEY", "serve-key")
    posted = []

    class FakeRunner:
        @staticmethod
        def http_json(method, url, token, body, key=None, timeout=30):
            if method == "GET":
                assert token == "serve-key"
                return 200, {}
            posted.append((url, token, body))
            return 200, {"status": "live", "endpoint_url": body.get("endpoint_url")}
    monkeypatch.setattr(m, "_runner", lambda: FakeRunner)
    assert m.register() == 0
    url, token, body = posted[0]
    assert url == f"https://console.drums.run/api/w/drums-labs/projects/osworld/deployments/{DEP}/status"
    assert token == "drums_sk_x"
    assert body == {"status": "live", "endpoint_url": "https://org--drums-serve-8a1f2c3d-serve.us-east.modal.direct/v1"}
    fake.Server.from_name.assert_called_with("drums-serve-8a1f2c3d", "Serve")
    posted.clear()
    assert m.register("stopped", "evaluation done") == 0
    assert posted[0][2] == {"status": "stopped", "reason": "evaluation done"}
