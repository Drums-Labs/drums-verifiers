"""DrumsEnv's stop signals (run bef5b925, 2026-12-08): a desktop create refused with 403 budget_exceeded (or another
stop code, or 402) stops the process from asking for desktops at the first refusal; any other 4xx does after
`refused_creates_max` in a row. The refusal is logged at ERROR, written to $DRUMS_STOP_FILE for drums_rl.py, kept in
the record row as `refused`, and every later episode fails at once without calling the gateway."""
import asyncio
import importlib.util
import json
import logging
import sys
import types
from pathlib import Path

import drums
import pytest

_spec = importlib.util.spec_from_file_location("drums_verifiers.taskset",
                                               Path(__file__).resolve().parents[1] / "src" / "drums_verifiers" / "taskset.py")
T = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("drums_verifiers.taskset_refusals_under_test", T)
_spec.loader.exec_module(T)


def _refused(status, code, msg="refused"):
    return drums.DrumsError(status, msg, {"error": msg, "code": code})


class Client:
    def __init__(self, errors):
        self.errors = list(errors)
        self.creates = 0

    def create(self, image, osw):
        self.creates += 1
        if self.errors:
            raise self.errors.pop(0)
        raise AssertionError("the test gives every create an answer")


def _env(client, rows, limit=8):
    env = types.SimpleNamespace(config=types.SimpleNamespace(unavailable_wait_s=0, admission_wait_s=0, fork_n=0,
                                                             refused_creates_max=limit),
                                taskset=types.SimpleNamespace(config=types.SimpleNamespace(url=None, token_file=None)))
    env._client = lambda: client
    env._admitted = lambda fn, *a, waits: T.DrumsEnv._admitted(env, fn, *a, waits=waits)
    env._record = lambda row: rows.append(row)
    env._cleanup = lambda *a, **k: T.DrumsEnv._cleanup(env, *a, **k)
    return env


def _episode(env):
    task = types.SimpleNamespace(data=types.SimpleNamespace(osworld={"id": "t1"}, drums_image="img"))
    return asyncio.run(T.DrumsEnv.run(env, task, agents=None))


@pytest.fixture
def stop_file(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "BREAKER", T.Breaker())
    path = tmp_path / "drums-stop.json"
    monkeypatch.setenv("DRUMS_STOP_FILE", str(path))
    return path


def test_budget_exceeded_stops_at_the_first_refusal(stop_file, caplog, capsys):
    c, rows = Client([_refused(403, "budget_exceeded", "this training run reached its spend cap of $1.00")]), []
    env = _env(c, rows)
    with caplog.at_level(logging.ERROR, logger="drums_verifiers"), pytest.raises(drums.DrumsError):
        _episode(env)
    assert rows[0]["refused"] == {"status": 403, "code": "budget_exceeded"} and rows[0]["episode_failed"] == "create"
    stop = json.loads(stop_file.read_text())
    assert stop["code"] == "budget_exceeded" and stop["stop_code"] is True and "spend cap" in stop["reason"]
    assert any(r.levelno == logging.ERROR and "budget_exceeded" in r.getMessage() for r in caplog.records)
    assert "ERROR drums_verifiers: stopping" in capsys.readouterr().err
    # every later episode fails at once: no further request reaches the gateway
    for _ in range(5):
        with pytest.raises(T.TrainingStopped):
            _episode(env)
    assert c.creates == 1


@pytest.mark.parametrize("status,code", [(402, "credits_required"), (403, "workspace_budget_exceeded"), (409, "run_cancelled"), (402, None)])
def test_other_stop_codes_and_any_402_stop_at_once(stop_file, status, code):
    env = _env(Client([_refused(status, code)]), [])
    with pytest.raises(drums.DrumsError):
        _episode(env)
    assert stop_file.exists()


def test_other_4xx_stop_after_n_in_a_row(stop_file):
    c, rows = Client([_refused(403, "forbidden")] * 3), []
    env = _env(c, rows, limit=3)
    for _ in range(2):
        with pytest.raises(drums.DrumsError):
            _episode(env)
    assert not stop_file.exists()
    with pytest.raises(drums.DrumsError):
        _episode(env)
    assert "3 desktop creates in a row were refused" in json.loads(stop_file.read_text())["reason"]
    with pytest.raises(T.TrainingStopped):
        _episode(env)
    assert c.creates == 3


def test_a_stop_file_another_worker_wrote_stops_this_one(stop_file):
    stop_file.write_text(json.dumps({"reason": "Drums refused a desktop for this run (HTTP 403 budget_exceeded)"}))
    c = Client([])
    with pytest.raises(T.TrainingStopped, match="budget_exceeded"):
        _episode(_env(c, []))
    assert c.creates == 0


def test_admission_and_unavailable_are_not_refusals():
    assert T.refusal(drums.Overloaded(429, "busy", {"code": "overloaded"})) is None
    assert T.refusal(drums.DaemonUnavailable(503, "down", None)) is None
    assert T.refusal(_refused(403, "budget_exceeded")) == {"status": 403, "code": "budget_exceeded"}
    assert T.is_stop({"status": 403, "code": "budget_exceeded"}) and not T.is_stop({"status": 403, "code": "forbidden"})
