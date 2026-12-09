"""Key check for every route of the vLLM server that templates/modal/serve.py starts, loaded with
`vllm serve --middleware serve_auth.require_key`.

vLLM's own --api-key / VLLM_API_KEY guards only the /v1, /v2, /inference and /cohere prefixes. /invocations (the same
generation as /v1), /tokenize, /detokenize, /pooling, /classify, /score, /rerank, /metrics and the rest stay open, so
anyone with the URL could use the model. This middleware asks for `Authorization: Bearer <key>` on every path except
GET /health (an unauthenticated liveness check that reveals nothing). Several keys can be valid at once
(DRUMS_SERVE_KEYS: one per line or comma separated, plus DRUMS_SERVE_KEY), so a key can be added or rotated without
locking out the others. Keys are compared as sha256 digests in constant time. With no key configured every request
is refused: the server fails closed.

Standard library only, plus the Starlette response class vLLM already ships.
"""
from __future__ import annotations

import hashlib
import hmac
import os

OPEN_PATHS = {("GET", "/health")}


def configured_keys(environ=None) -> list[bytes]:
    """sha256 digests of the valid keys, from DRUMS_SERVE_KEYS and DRUMS_SERVE_KEY. Blank entries are ignored."""
    env = os.environ if environ is None else environ
    raw = (env.get("DRUMS_SERVE_KEYS") or "").replace(",", "\n").splitlines() + [env.get("DRUMS_SERVE_KEY") or ""]
    keys = []
    for k in raw:
        k = k.strip()
        if k:
            keys.append(hashlib.sha256(k.encode()).digest())
    return keys


def allowed(method: str, path: str, authorization: str | None, keys: list[bytes]) -> bool:
    """True when the request may reach vLLM: an open path, or a Bearer token equal to one of the keys."""
    if (method.upper(), path) in OPEN_PATHS:
        return True
    if not keys or not authorization:
        return False
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return False
    digest = hashlib.sha256(token.strip().encode()).digest()
    ok = False
    for k in keys:  # no early exit: the time does not depend on which key matched
        ok |= hmac.compare_digest(digest, k)
    return ok


_KEYS = configured_keys()


async def require_key(request, call_next):
    """vLLM HTTP middleware (a coroutine function, registered with app.middleware("http"))."""
    if allowed(request.method, request.url.path, request.headers.get("authorization"), _KEYS):
        return await call_next(request)
    from starlette.responses import JSONResponse
    return JSONResponse({"error": {"message": "a valid API key is required (Authorization: Bearer <key>)",
                                   "type": "unauthorized", "code": 401}}, status_code=401,
                        headers={"WWW-Authenticate": "Bearer"})
