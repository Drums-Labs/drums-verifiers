"""DrumsEnv._admitted asks again only when nothing was started: drumsd's 429 Overloaded, or the gateway's 503 whose
body says `details.started: false` (its control-plane database did not answer a create; run 0da0cf55 lost 36 step-2
episodes to five such seconds on 2026-12-08)."""
import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import drums
import pytest

# this checkout's taskset.py, whichever drums_verifiers is installed
_spec = importlib.util.spec_from_file_location("drums_verifiers.taskset",
                                               Path(__file__).resolve().parents[1] / "src" / "drums_verifiers" / "taskset.py")
T = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("drums_verifiers.taskset_under_test", T)
_spec.loader.exec_module(T)


def _503(started, retry_after=None):
    e = drums.DaemonUnavailable(503, "a backend service is unavailable; try again: the control-plane database did not answer",
                                {"error": "...", "code": "retryable_infrastructure_failure",
                                 "details": {"upstream": {"service": "control_plane_db"}, "started": started}})
    e.retry_after = retry_after
    return e


def _run(fn, *, unavailable_wait_s=120.0, admission_wait_s=900.0, monkeypatch):
    slept: list[float] = []

    async def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr(T.asyncio, "sleep", fake_sleep)
    env = types.SimpleNamespace(config=types.SimpleNamespace(unavailable_wait_s=unavailable_wait_s, admission_wait_s=admission_wait_s))
    waits: list = []
    out = asyncio.run(T.DrumsEnv._admitted(env, fn, waits=waits))
    return out, waits, slept


def _failing(errors):
    errors = list(errors)

    def create():
        if errors:
            raise errors.pop(0)
        return "desktop"
    return create


def test_a_503_that_started_nothing_is_asked_again_with_backoff_and_retry_after(monkeypatch):
    out, waits, slept = _run(_failing([_503(False, retry_after=2), _503(False), _503(False, retry_after=7)]), monkeypatch=monkeypatch)
    assert out == "desktop"
    assert slept == [2.0, 4.0, 8.0]          # backoff, never less than Retry-After (7 < 8)
    assert [w["reason"] for w in waits] == ["unavailable"] * 3
    assert waits[0]["upstream"] == "control_plane_db" and waits[0]["op"] == "create"


def test_retry_after_longer_than_the_backoff_is_honoured(monkeypatch):
    _, _, slept = _run(_failing([_503(False, retry_after=10)]), monkeypatch=monkeypatch)
    assert slept == [10.0]


@pytest.mark.parametrize("started", ["unknown", None, True])
def test_a_503_that_may_have_started_a_desktop_is_not_retried(monkeypatch, started):
    with pytest.raises(drums.DaemonUnavailable):
        _run(_failing([_503(started)]), monkeypatch=monkeypatch)


def test_no_reply_at_all_is_not_retried(monkeypatch):
    with pytest.raises(drums.DaemonUnavailable):
        _run(_failing([drums.DaemonUnavailable(0, "drumsd unreachable on POST /v1/slots (the outcome is unknown)")]), monkeypatch=monkeypatch)


def test_it_gives_up_after_unavailable_wait_s(monkeypatch):
    with pytest.raises(drums.DaemonUnavailable):
        _run(_failing([_503(False)] * 50), unavailable_wait_s=0, monkeypatch=monkeypatch)


def test_nothing_started_reads_only_an_explicit_false():
    assert T.nothing_started(_503(False))
    assert not T.nothing_started(_503("unknown"))
    assert not T.nothing_started(drums.DaemonUnavailable(503, "x", None))
    assert not T.nothing_started(drums.DaemonUnavailable(0, "x", {"details": {"started": False}}))
