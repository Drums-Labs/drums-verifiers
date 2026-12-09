"""Serve the base model or a trained checkpoint of this config as an OpenAI-compatible endpoint (vLLM) in YOUR Modal
account, for a self-hosted deployment in the Drums console. The server is vLLM with the recipe's serving settings
(tool_call_parser qwen3_coder, reasoning_parser qwen3, max_model_len 32768), so the model answers with the same tool
calls it was trained with. Callers send `Authorization: Bearer <DRUMS_SERVE_KEY>`; nobody else gets an answer, on any route
but GET /health (templates/common/serve_auth.py: vLLM's own --api-key leaves /invocations, /tokenize and others open).
Several keys can be valid at once: DRUMS_SERVE_KEYS in the secret, one per line or comma separated.

    export DRUMS_DEPLOYMENT_ID=<the deployment's id in the console>   # the served model name; the app is drums-serve-<8>
    export DRUMS_SERVE_MODEL=base                                     # or step_<n>, a checkpoint of [run] name
    modal secret create drums-serve DRUMS_SERVE_KEY=<a long random key>  # once; callers send it as the Bearer token
    modal run templates/modal/app.py::export --step <n>               # a checkpoint only: DCP -> HF safetensors (CPU)
    modal deploy templates/modal/serve.py                             # prints the URL; nothing runs until called
    python templates/modal/serve.py register                          # waits until it answers, then reports it live
    python templates/modal/serve.py register --status stopped         # after `modal app stop drums-serve-<8>`

`register` reports to the console at [drums] console_api with DRUMS_CONSOLE_TOKEN (or DRUMS_TOKEN), a key with
training:write.

The endpoint is a Modal Server (`@app.server`, URL `https://<...>.modal.direct`), not a web function: a web function
answers 303 to any request that has not started its response within 150 s (Modal's limit for every web function type;
measured: 303 at 150.1 s), which a cold 27B container or a long queue easily reaches. A Server proxies the request to
the container for as long as it takes. While no container is up (scaled to zero, or starting) a Server answers 503 at
once instead of queueing: callers retry a 503 until the model is warm (the Drums eval worker and SDK do).

Scaling ([serve]): `min_containers` replicas stay up (0 = scale to zero; `warm` changes it without a redeploy),
`max_containers` at most, a new replica is started when a replica holds more than `target_concurrency` requests, and a
replica takes at most `max_concurrency` (vLLM --max-num-seqs is the same number). An idle replica stops after
`scaledown_min` minutes. Requests of one conversation can carry `Modal-Routing-Affinity-Key: <conversation id>` so they
land on the replica that has its prefix cached.

    python templates/modal/serve.py warm --min 1     # keep one replica up (billed while up); --min 0 to scale to zero
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent / "common"
CONFIG_PATH = Path(os.environ.get("DRUMS_RL_CONFIG") or HERE.parent / "rl-config.toml")
IN_CONTAINER = "/opt/drums-rl"


def _config() -> dict:
    if modal.is_local():
        return tomllib.loads(CONFIG_PATH.read_text())
    return tomllib.loads(Path(IN_CONTAINER, "rl-config.toml").read_text())


CFG = _config()
IMG, M = CFG["image"], CFG.get("modal", {})
SERVE = {"gpu": "H200:1", "min_containers": 0, "max_containers": 1, "target_concurrency": 16, "max_concurrency": 64,
         "scaledown_min": 15, "secret": "drums-serve", "routing_region": "us-east", **CFG.get("serve", {})}
PORT = 8000


def serve_settings(cfg: dict, environ: dict) -> dict:
    """What a deploy serves, from the deploying shell (baked into the app at `modal deploy`): the deployment id (the
    served model name and the app name) and the model, `base` or `step_<n>` of [run] name. Raises on anything else."""
    dep = (environ.get("DRUMS_DEPLOYMENT_ID") or "").strip().lower()
    if not (len(dep) == 36 and all(c in "0123456789abcdef-" for c in dep)):
        raise SystemExit("DRUMS_DEPLOYMENT_ID: the deployment's id from the console (a UUID)")
    model = (environ.get("DRUMS_SERVE_MODEL") or "base").strip()
    if model == "base":
        path = cfg["model"]["repo"]
    elif model.startswith("step_") and model[5:].isdigit():
        path = f"/runs/exports/{cfg['run']['name']}/{model}"
    else:
        raise SystemExit("DRUMS_SERVE_MODEL: `base` or step_<n>")
    return {"deployment_id": dep, "model": model, "path": path, "app": f"drums-serve-{dep.replace('-', '')[:8]}"}


def vllm_command(cfg: dict, s: dict, gpus: int) -> list[str]:
    """`vllm serve` with the recipe's serving settings (templates/common/eval-inference.toml). Keys are checked by the
    serve_auth middleware on every route (it reads DRUMS_SERVE_KEY / DRUMS_SERVE_KEYS from the environment), never put
    on the command line. vLLM's --api-key is not used: it guards only some prefixes and takes one key from the env."""
    cmd = ["/app/.venv/bin/vllm", "serve", s["path"], "--served-model-name", s["deployment_id"], "--host", "0.0.0.0",
           "--port", str(PORT), "--dtype", "bfloat16", "--max-model-len", "32768", "--tensor-parallel-size", str(gpus),
           "--gpu-memory-utilization", "0.9", "--enable-prefix-caching", "--enable-auto-tool-choice",
           "--max-num-seqs", str(int(SERVE["max_concurrency"])),
           "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
           "--middleware", "serve_auth.require_key"]
    if s["model"] == "base" and cfg["model"].get("revision"):
        cmd += ["--revision", cfg["model"]["revision"]]
    return cmd


S = serve_settings(CFG, os.environ) if modal.is_local() else {
    k: os.environ[f"DRUMS_SERVE_{k.upper()}"] for k in ("deployment_id", "model", "path", "app")}
GPUS = int(str(SERVE["gpu"]).split(":")[1]) if ":" in str(SERVE["gpu"]) else 1

app = modal.App(S["app"])
# The same image as templates/modal/app.py (same Dockerfile and build arguments, so Modal reuses its layers).
image = modal.Image.from_dockerfile(
    COMMON / "Dockerfile", context_dir=COMMON,
    build_args={"PRIME_RL_COMMIT": IMG["prime_rl_commit"], "DRUMS_VERIFIERS": IMG["drums_verifiers"],
                "DRUMS_SDK": IMG["drums_sdk"]},
).add_local_file(CONFIG_PATH, f"{IN_CONTAINER}/rl-config.toml").add_local_file(COMMON / "serve_auth.py", f"{IN_CONTAINER}/serve_auth/serve_auth.py")
weights = modal.Volume.from_name(M.get("weights_volume", "drums-rl-weights"), version=2)
runs = modal.Volume.from_name(M.get("runs_volume", "drums-rl-runs"), version=2)
ENV = {f"DRUMS_SERVE_{k.upper()}": v for k, v in S.items()} | {"HF_HOME": "/weights/hf", "HF_HUB_OFFLINE": "1"}


def _start_vllm() -> subprocess.Popen:
    if S["model"] != "base" and not Path(S["path"], "config.json").exists():
        raise RuntimeError(f"{S['path']} has no export: run `modal run templates/modal/app.py::export --step {S['model'][5:]}`")
    if not (os.environ.get("DRUMS_SERVE_KEY") or os.environ.get("DRUMS_SERVE_KEYS")):
        raise RuntimeError(f"the {SERVE['secret']} secret has neither DRUMS_SERVE_KEY nor DRUMS_SERVE_KEYS")
    env = {k: v for k, v in os.environ.items() if k != "VLLM_API_KEY"}
    env["PYTHONPATH"] = f"{IN_CONTAINER}/serve_auth" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
    cmd = vllm_command(CFG, S, GPUS)
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, env=env)


def wait_local_health(proc, deadline_s: float = 40 * 60, sleep=time.sleep) -> float:
    """Block until vLLM answers GET /health inside the container (the Server routes requests only after this)."""
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited with code {proc.returncode} before it was ready")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return time.time() - t0
        except Exception:  # noqa: BLE001 - not up yet
            sleep(1)
    raise RuntimeError("vllm did not answer /health in time")


# unauthenticated=True: Modal's proxy token is not asked for; serve_auth asks every route but GET /health for a key.
@app.server(image=image, gpu=SERVE["gpu"], volumes={"/weights": weights, "/runs": runs},
            secrets=[modal.Secret.from_name(SERVE["secret"])], env=ENV,
            min_containers=int(SERVE["min_containers"]), max_containers=int(SERVE["max_containers"]),
            target_concurrency=int(SERVE["target_concurrency"]), max_concurrency=int(SERVE["max_concurrency"]),
            scaledown_window=int(float(SERVE["scaledown_min"]) * 60), startup_timeout=40 * 60, port=PORT,
            unauthenticated=True, exit_grace_period=30, routing_region=str(SERVE["routing_region"]))
class Serve:
    @modal.enter()
    def start(self) -> None:
        self.proc = _start_vllm()
        print(f"[serve] vllm ready after {wait_local_health(self.proc):.0f} s", flush=True)

    @modal.exit()
    def stop(self) -> None:
        self.proc.terminate()


# --- reporting the endpoint to the console (run locally: python templates/modal/serve.py register) ---------------------

def _runner():
    import importlib.util
    spec = importlib.util.spec_from_file_location("drums_rl", COMMON / "drums_rl.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    return r


def wait_ready(url: str, key: str, deadline_s: float, http_json, sleep=time.sleep) -> bool:
    """Poll GET <url>/v1/models with the key until vLLM answers 200 (the first call starts a container: loading 27B
    weights takes minutes) or the deadline passes."""
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        code, _ = http_json("GET", f"{url}/v1/models", key, None, timeout=120)
        if code == 200:
            return True
        sleep(10)       # a Server answers 503 at once while no replica is up
    return False


def register(status: str = "live", reason: str = "") -> int:
    r = _runner()
    api = (os.environ.get("DRUMS_CONSOLE_API") or CFG["drums"].get("console_api") or "").rstrip("/")
    token = os.environ.get("DRUMS_CONSOLE_TOKEN") or os.environ.get("DRUMS_TOKEN") or ""
    if not (api and token):
        raise SystemExit("[drums] console_api (or DRUMS_CONSOLE_API) and DRUMS_CONSOLE_TOKEN (or DRUMS_TOKEN) are needed")
    body: dict = {"status": status}
    if status == "live":
        url = modal.Server.from_name(S["app"], "Serve").get_url().rstrip("/")
        key = os.environ.get("DRUMS_SERVE_KEY") or (os.environ.get("DRUMS_SERVE_KEYS") or "").replace(",", "\n").strip().split("\n")[0].strip()
        if not key:
            raise SystemExit("DRUMS_SERVE_KEY: the key in the drums-serve secret, to check the endpoint answers")
        print(f"waiting for {url}/v1/models (the first call starts the container) ...", flush=True)
        if not wait_ready(url, key, 45 * 60, r.http_json):
            raise SystemExit("the endpoint did not answer within 45 minutes; see `modal app logs " + S["app"] + "`")
        body["endpoint_url"] = f"{url}/v1"
    elif reason:
        body["reason"] = reason
    code, out = r.http_json("POST", f"{api}/deployments/{S['deployment_id']}/status", token, body)
    if not 200 <= code < 300:
        raise SystemExit(f"the console answered {code or 'nothing'}: {(out or {}).get('message', '')}")
    print(f"deployment {S['deployment_id']}: {out.get('status')} {out.get('endpoint_url') or ''}".rstrip(), flush=True)
    return 0


def warm(min_containers: int) -> int:
    """Keep `min_containers` replicas up (0: scale to zero), without a redeploy. Billed while a replica is up."""
    if not 0 <= min_containers <= int(SERVE["max_containers"]):
        raise SystemExit(f"--min must be 0 to [serve] max_containers ({SERVE['max_containers']})")
    modal.Server.from_name(S["app"], "Serve").update_autoscaler(min_containers=min_containers)
    print(f"{S['app']}: min_containers = {min_containers}", flush=True)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="report this deployment's status to the Drums console, or keep it warm")
    ap.add_argument("cmd", choices=["register", "warm"])
    ap.add_argument("--status", default="live", choices=["provisioning", "live", "stopped", "failed"])
    ap.add_argument("--reason", default="")
    ap.add_argument("--min", type=int, default=1, help="warm: replicas to keep up")
    a = ap.parse_args()
    sys.exit(register(a.status, a.reason) if a.cmd == "register" else warm(a.min))
