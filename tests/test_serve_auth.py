"""serve_auth: the key check vLLM runs on every route (templates/common/serve_auth.py). Offline."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("serve_auth", ROOT / "templates/common/serve_auth.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)


def keys(**env):
    return sa.configured_keys(env)


def test_open_route_is_only_get_health():
    k = keys(DRUMS_SERVE_KEY="secret-a")
    assert sa.allowed("GET", "/health", None, k)
    assert not sa.allowed("POST", "/health", None, k)
    for path in ("/invocations", "/tokenize", "/detokenize", "/v1/models", "/v1/chat/completions", "/metrics",
                 "/pooling", "/score", "/rerank", "/version", "/"):
        assert not sa.allowed("POST", path, None, k), path
        assert not sa.allowed("GET", path, "Bearer wrong", k), path
        assert sa.allowed("POST", path, "Bearer secret-a", k), path


def test_several_keys_and_rotation():
    k = keys(DRUMS_SERVE_KEYS="one, two\nthree\n\n", DRUMS_SERVE_KEY="legacy")
    for t in ("one", "two", "three", "legacy"):
        assert sa.allowed("POST", "/invocations", f"Bearer {t}", k)
    assert sa.allowed("POST", "/invocations", "bearer one", k)
    assert not sa.allowed("POST", "/invocations", "Basic one", k)
    assert not sa.allowed("POST", "/invocations", "Bearer ", k)
    assert not sa.allowed("POST", "/invocations", "Bearer four", k)


def test_fails_closed_without_keys():
    assert sa.configured_keys({}) == []
    assert not sa.allowed("POST", "/v1/models", "Bearer anything", [])
    assert sa.allowed("GET", "/health", None, [])


def test_middleware_answers_401_before_the_app():
    starlette = pytest.importorskip("starlette")
    from starlette.applications import Starlette
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    sa._KEYS = keys(DRUMS_SERVE_KEYS="k1,k2")
    app = Starlette(routes=[Route("/invocations", lambda r: PlainTextResponse("generated"), methods=["POST"]),
                            Route("/health", lambda r: PlainTextResponse("ok"))])
    # what FastAPI's app.middleware("http") (vLLM --middleware with a coroutine) installs
    app.add_middleware(BaseHTTPMiddleware, dispatch=sa.require_key)
    c = TestClient(app)
    r = c.post("/invocations", json={"prompt": "hi"})
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer" and "generated" not in r.text
    assert c.post("/invocations", json={}, headers={"Authorization": "Bearer k2"}).text == "generated"
    assert c.get("/health").text == "ok"
