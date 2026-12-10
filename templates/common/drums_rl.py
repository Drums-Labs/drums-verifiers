"""drums_rl: one runner for prime-rl + Drums on your own GPUs, used unchanged by templates/modal (inside a Modal container)
and templates/gpu-box (inside the same image on any 8-GPU Linux machine). Standard library only.

    python3 drums_rl.py download                 fetch the pinned model into the weights volume (CPU)
    python3 drums_rl.py check                    imports, Drums health, render + `rl --dry-run` (CPU)
    python3 drums_rl.py scan                     the untrained model on the training tasks, K = 2, plus the pool report
    python3 drums_rl.py smoke                    one optimizer step end to end (all GPUs)
    python3 drums_rl.py train                    the run; resumes, moves partial checkpoints aside, stops at the budget
    python3 drums_rl.py evaluate --model M --split heldout --k 6 --tag T
    python3 drums_rl.py export [--step N]        a DCP checkpoint -> HF safetensors (CPU)
    python3 drums_rl.py spend                    the GPU-spend ledger
    python3 drums_rl.py render --out DIR         the rendered TOMLs, for reading or a dry run elsewhere
    python3 drums_rl.py pool-report RECORDS --group-size 8 [--last N]

Layout: weights in $DRUMS_RL_WEIGHTS (default /weights; HF cache under hf/), runs in $DRUMS_RL_RUNS (default /runs):
tasks/<split>/tasks.jsonl (copied there by `prepare`), <run name>/ (prime-rl's run dir), exports/, spend.jsonl.
The config is $DRUMS_RL_CONFIG (default ../rl-config.toml next to this folder). Secrets: DRUMS_URL and DRUMS_TOKEN come
from the environment only; nothing here reads, prints or writes them.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import uuid
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIME_RL = Path(os.environ.get("DRUMS_RL_PRIME_RL", "/app"))
UV_RUN = ["uv", "run", "--no-sync"]   # a plain `uv run` re-syncs the venv to prime-rl's lock and REMOVES drums-verifiers


def weights_dir() -> Path:
    return Path(os.environ.get("DRUMS_RL_WEIGHTS", "/weights"))


def runs_dir() -> Path:
    return Path(os.environ.get("DRUMS_RL_RUNS", "/runs"))


# --- config -----------------------------------------------------------------------------------------------------------

DEFAULTS = {
    "model": {}, "gpus": {"count": 8, "inference": 2, "trainer": 6, "region": "", "cpu": 32, "memory_gib": 256},
    "drums": {}, "tasks": {"desktops": 128},
    "run": {"name": "train", "seed": 1, "max_steps": 64, "ckpt_interval": 1, "recipe": "common/prime-rl-drums.toml",
            "batch_size": 128, "max_turns": 0, "method": "rl", "adapter": "full", "init_from": ""},
    "lora": {"rank": 16, "alpha": 32.0, "lr": 3e-5},
    "sft": {"data": "sft", "lr": 1e-5, "batch_size": 16, "seq_len": 32768, "recipe": "common/prime-rl-sft.toml",
            "renderer": "qwen3.5", "vision": True, "loader_sharing_strategy": ""},
    "budget": {"usd": 0, "hours": 0}, "prices": {"cpu_core_hour": 0.0, "memory_gib_hour": 0.0, "box_usd_per_hour": 0},
}


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path or os.environ.get("DRUMS_RL_CONFIG") or HERE.parent / "rl-config.toml")
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    cfg = {k: {**v, **raw.get(k, {})} for k, v in DEFAULTS.items()}
    cfg.update({k: v for k, v in raw.items() if k not in cfg})
    g = cfg["gpus"]
    if g["inference"] + g["trainer"] != g["count"]:
        raise ValueError(f"[gpus] inference ({g['inference']}) + trainer ({g['trainer']}) must equal count ({g['count']})")
    if not cfg["model"].get("repo"):
        raise ValueError("[model] repo is required")
    r = cfg["run"]
    if not (isinstance(r["batch_size"], int) and r["batch_size"] >= 1):
        raise ValueError(f"[run] batch_size must be a positive integer (samples per step), not {r['batch_size']!r}")
    if not (isinstance(r["max_turns"], int) and 0 <= r["max_turns"] <= MAX_TURNS_CEILING):
        raise ValueError(f"[run] max_turns must be 0 (the recipe's own) or 1 to {MAX_TURNS_CEILING}, not {r['max_turns']!r}")
    if r["method"] not in METHODS:
        raise ValueError(f"[run] method must be one of {METHODS}, not {r['method']!r}")
    if r["adapter"] not in ADAPTERS:
        raise ValueError(f"[run] adapter must be one of {ADAPTERS}, not {r['adapter']!r}")
    if r["init_from"] and not (isinstance(r["init_from"], str) and INIT_FROM.match(r["init_from"])):
        raise ValueError(f"[run] init_from must be a checkpoint step directory (<run dir>/checkpoints/step_N), "
                         f"not {r['init_from']!r}")
    if r["init_from"] and r["method"] != "rl":
        raise ValueError("[run] init_from starts an RL run from another run's checkpoint; an SFT run cannot use it")
    if cfg["sft"].get("loader_sharing_strategy", "") not in LOADER_SHARING_STRATEGIES:
        raise ValueError(f"[sft] loader_sharing_strategy must be file_system or empty, "
                         f"not {cfg['sft']['loader_sharing_strategy']!r}")
    lo = cfg["lora"]
    if not (isinstance(lo["rank"], int) and 1 <= lo["rank"] <= 256):
        raise ValueError(f"[lora] rank must be 1 to 256, not {lo['rank']!r}")
    cfg["_path"] = str(path)
    cfg["_dir"] = str(path.parent)
    return cfg


INIT_FROM = re.compile(r"^/\S+/checkpoints/step_\d+$")
"""[run] init_from: a complete prime-rl checkpoint step directory of another run (an SFT or an RL run of the same model,
with the same [run] adapter and [lora] rank). The trainer loads only its weights; the run starts at step 0 with a fresh
optimizer (prime-rl's trainer.model.init_from). On Modal it usually sits on the other run's volume, mounted read-only
at /init by [modal] init_volume."""

METHODS = ("rl", "sft")
"""[run] method: `rl` (GRPO on Drums desktops, the default) or `sft` (supervised, on rows drums_sft.py wrote)."""
ADAPTERS = ("full", "lora")
"""[run] adapter: `full` trains every weight; `lora` trains low-rank adapters on a frozen base ([lora] rank/alpha/lr).
LoRA needs prime-rl's filesystem weight broadcast (vLLM loads adapters from disk), so the recipe's nccl broadcast is
switched for it."""


def lora_rl_text(text: str, cfg: dict) -> str:
    """The RL recipe with LoRA on: [trainer.model.lora], the LoRA learning rate, vLLM adapters on, filesystem
    broadcast. Each edit must find its line, so a recipe that changed shape fails loudly instead of training full."""
    lo = cfg["lora"]
    edits = [
        (r'(?m)^(\[weight_broadcast\]\s*\ntype\s*=\s*)"nccl"', r'\1"filesystem"'),
        (r"(?m)^(\[trainer\.optim\][^\[]*?\nlr\s*=\s*)[0-9.eE+-]+", rf"\g<1>{lo['lr']}"),
        (r"(?m)^(\[inference\.vllm\]\s*\n)", rf"\1enable_lora = true\nmax_lora_rank = {max(16, lo['rank'])}\n"),
    ]
    for pat, rep in edits:
        text, n = re.subn(pat, rep, text, count=1)
        if n != 1:
            raise ValueError(f"[run] adapter = lora: the recipe has no line for {pat!r}")
    return text + f"\n[trainer.model.lora]\nrank = {lo['rank']}\nalpha = {float(lo['alpha'])}\n"


def lora_sft_text(text: str, cfg: dict) -> str:
    lo = cfg["lora"]
    text, n = re.subn(r'(?m)^(lr\s*=\s*)[0-9.eE+-]+', rf"\g<1>{lo['lr']}", text, count=1)
    if n != 1:
        raise ValueError("[run] adapter = lora: the SFT recipe has no lr line")
    return text + f"\n[model.lora]\nrank = {lo['rank']}\nalpha = {float(lo['alpha'])}\n"


def sft_values(cfg: dict) -> dict:
    runs, g, r, sf = runs_dir(), cfg["gpus"], cfg["run"], cfg["sft"]
    data = Path(sf["data"])
    data = data if data.is_absolute() else runs / data
    return {"MAX_STEPS": int(r["max_steps"]), "OUTPUT_DIR": str(runs), "RUN_NAME": r["name"], "MODEL": cfg["model"]["repo"],
            "GPUS": int(g["count"]), "CKPT_INTERVAL": int(r["ckpt_interval"]), "LR": float(sf["lr"]),
            "DATA_DIR": str(data), "BATCH_SIZE": int(sf["batch_size"]), "SEQ_LEN": int(sf["seq_len"]),
            "SEED": int(r["seed"]), "RENDERER": str(sf["renderer"])}


def render_sft(cfg: dict) -> str:
    p = Path(cfg["sft"]["recipe"])
    text = (p if p.is_absolute() else Path(cfg["_dir"]) / p).read_text()
    vlm = "[model.vlm]\nfreeze_vision_encoder = true" if cfg["sft"].get("vision", True) else ""
    text = text.replace("# @VLM_LINES@", vlm)
    text = render(text, sft_values(cfg))
    return lora_sft_text(text, cfg) if cfg["run"]["adapter"] == "lora" else text


MAX_TURNS_CEILING = 100
"""[run] max_turns above this is refused (each turn is a model call and a screenshot; the context window ends it anyway)."""
MAX_TURNS_LINE = re.compile(r"(?m)^(env\.agent\.max_turns\s*=\s*)\d+")


def recipe_text(cfg: dict) -> str:
    """The recipe, with every `env.agent.max_turns = N` line set to [run] max_turns when that is not 0. The console's
    run form writes max_turns there, so the run page and the trainer agree on the turn limit."""
    text = recipe_path(cfg).read_text()
    turns = int(cfg["run"].get("max_turns") or 0)
    if turns:
        text, n = MAX_TURNS_LINE.subn(lambda m: f"{m.group(1)}{turns}", text)
        if n == 0:
            raise ValueError(f"[run] max_turns = {turns}, but the recipe {recipe_path(cfg)} has no env.agent.max_turns line")
    return text


PIN_RE = re.compile(r"^drums-verifiers\s*(==\s*\d+\.\d+\.\d+\S*|@\s*git\+https://\S+@[0-9a-f]{40})$")


def image_pin_problem(spec: str, environ=None) -> str | None:
    """None when [image] drums_verifiers names a release (==X.Y.Z) or a full commit sha; else why it is refused.
    DRUMS_RL_ALLOW_UNPINNED=1 lets an unpinned spec through (a deliberate try, never a study)."""
    environ = os.environ if environ is None else environ
    if PIN_RE.match(spec.strip()):
        return None
    if environ.get("DRUMS_RL_ALLOW_UNPINNED") == "1":
        return None
    why = "still the placeholder PIN_A_COMMIT" if "PIN_A_COMMIT" in spec else "not a release (==X.Y.Z) or a 40-character commit sha"
    return (f"[image] drums_verifiers = {spec!r} is {why}. Put the commit you run there (see rl-config.toml), "
            "or set DRUMS_RL_ALLOW_UNPINNED=1 for a deliberate unpinned build")


def recipe_path(cfg: dict) -> Path:
    p = Path(cfg["run"]["recipe"])
    return p if p.is_absolute() else Path(cfg["_dir"]) / p


# --- rendering --------------------------------------------------------------------------------------------------------

PLACEHOLDER = re.compile(r'\["@([A-Z_]+)@"\]|"@([A-Z_]+)@"')


def render(template: str, values: dict) -> str:
    """Replace every "@NAME@" (a TOML string) and ["@NAME@"] (a one-item list) with the JSON of values[NAME]. JSON strings,
    numbers and lists of strings are valid TOML. A placeholder without a value is an error."""
    missing = []

    def sub(m):
        name = m.group(1) or m.group(2)
        if name not in values:
            missing.append(name)
            return m.group(0)
        v = values[name]
        if m.group(1) and not isinstance(v, list):
            v = [v]
        return json.dumps(v)
    out = PLACEHOLDER.sub(sub, template)
    if missing:
        raise KeyError(f"no value for {sorted(set(missing))}")
    return out


def agent_lines(recipe_text: str) -> str:
    """The recipe's env.taskset.task.* and env.agent.* lines (the evaluation runs the agent exactly as training does)."""
    keep = [line for line in recipe_text.splitlines() if line.startswith(("env.taskset.task.", "env.agent."))]
    return "\n".join(keep) + "\n"


def explode_tasks(split_dir: Path, out_dir: Path) -> list[str]:
    """tasks.jsonl -> <out_dir>/<id>.json (what drums-verifiers' tasks_dir reads). Idempotent; returns ids in file order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = []
    with open(split_dir / "tasks.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            task = json.loads(line)
            ids.append(task["id"])
            p = out_dir / f"{task['id']}.json"
            text = json.dumps(task, sort_keys=True, ensure_ascii=False) + "\n"
            if not (p.exists() and p.read_text() == text):
                p.write_text(text)
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate task ids in {split_dir}")
    if not ids:
        raise ValueError(f"no tasks in {split_dir}/tasks.jsonl")
    return ids


def train_values(cfg: dict, ids: list[str], tasks_dir: Path, smoke: bool = False) -> dict:
    runs, g, r = runs_dir(), cfg["gpus"], cfg["run"]
    name = r["name"] + ("-smoke" if smoke else "")
    desktops = int(cfg["tasks"]["desktops"])
    inflight = 8 if smoke else desktops
    return {"MAX_STEPS": 1 if smoke else int(r["max_steps"]), "OUTPUT_DIR": str(runs), "RUN_NAME": name,
            "MODEL": cfg["model"]["repo"], "GPUS": int(g["count"]), "INFER_GPUS": int(g["inference"]),
            "TRAIN_GPUS": int(g["trainer"]), "CKPT_INTERVAL": int(r["ckpt_interval"]),
            "CONVERSION_DIR": str(runs / "conversion"), "BATCH_SIZE": 8 if smoke else int(r["batch_size"]),
            "MIN_INFLIGHT": 1 if smoke else max(1, (3 * desktops) // 4), "MAX_INFLIGHT": inflight,
            "SEED": int(r["seed"]), "TASKS_DIR": str(tasks_dir), "TASK_IDS": ids,
            "RECORD_PATH": str(runs / name / "drums-record.jsonl")}


def render_train(cfg: dict, ids: list[str], tasks_dir: Path, smoke: bool = False) -> str:
    text = render(recipe_text(cfg), train_values(cfg, ids, tasks_dir, smoke))
    return lora_rl_text(text, cfg) if cfg["run"].get("adapter") == "lora" else text


def render_eval(cfg: dict, model: str, ids: list[str], tasks_dir: Path, k: int, tag: str, inflight: int) -> tuple[str, str]:
    out = runs_dir() / "eval" / tag
    inf = render((HERE / "eval-inference.toml").read_text(),
                 {"OUTPUT_DIR": str(out / "inference"), "MODEL": model, "GPUS": 2})
    ev = (HERE / "eval.toml").read_text()
    marker = next(line for line in ev.splitlines() if line.startswith("# @AGENT_LINES@"))
    ev = ev.replace(marker, agent_lines(recipe_text(cfg)).rstrip("\n"))
    ev = render(ev, {"MODEL": model, "K": int(k), "OUTPUT_DIR": str(out), "TAG": tag, "INFLIGHT": int(inflight),
                     "TASKS_DIR": str(tasks_dir), "TASK_IDS": ids, "RECORD_PATH": str(out / f"{tag}.jsonl")})
    return inf, ev


# --- checkpoints ------------------------------------------------------------------------------------------------------

def step_number(p: Path) -> int | None:
    m = re.fullmatch(r"step_(\d+)", p.name)
    return int(m.group(1)) if m else None


def complete(step_dir: Path) -> bool:
    """A checkpoint is complete when the trainer's part finished (trainer/.metadata). D1: a preemption between the
    orchestrator's save and the trainer's left step_3 with only the orchestrator's progress, and prime-rl's --resume
    picked it by name and failed."""
    return (step_dir / "trainer" / ".metadata").exists()


def latest_complete(run_dir: Path) -> Path | None:
    steps = [(step_number(p), p) for p in (run_dir / "checkpoints").glob("step_*") if step_number(p) is not None]
    done = [p for n, p in sorted(steps) if complete(p)]
    return done[-1] if done else None


def move_partial_steps(run_dir: Path) -> list[str]:
    """Move every incomplete step_N out of checkpoints/ into checkpoints-partial/ (kept, never deleted), so --resume
    lands on the newest complete checkpoint. Returns the moved names."""
    ckpt = run_dir / "checkpoints"
    moved = []
    for p in sorted(ckpt.glob("step_*")) if ckpt.is_dir() else []:
        if step_number(p) is not None and not complete(p):
            dest = run_dir / "checkpoints-partial" / f"{p.name}-{int(time.time())}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dest))
            moved.append(p.name)
    return moved


# --- spend ledger and the budget --------------------------------------------------------------------------------------

BROAD_REGIONS = {"us", "eu", "ap", "uk", "ca", "jp", "au"}


def region_multiplier(region: str) -> float:
    """Modal bills a region pin on top of the base price: broad regions 1.15x, narrow ones 1.75x (read 2026-11-16)."""
    if not region:
        return 1.0
    return 1.15 if region in BROAD_REGIONS else 1.75


RATES_FILE = "rates.json"


def prices(cfg: dict) -> dict:
    """[prices] of the config, overridden by the rates `launch` read from Modal at launch (`modal billing rates`, saved
    as <runs>/rates.json), so the meter charges what Modal bills even when the config's prices are stale. On a GPU box
    the config alone counts."""
    p = dict(cfg["prices"])
    if os.environ.get("DRUMS_RL_PLATFORM") == "gpu-box":
        return p
    try:
        live = json.loads((runs_dir() / RATES_FILE).read_text()).get("prices") or {}
    except (OSError, ValueError):
        return p
    p.update({k: float(v) for k, v in live.items() if isinstance(v, (int, float))})
    return p


def usd_per_hour(cfg: dict, gpu_name: str, gpus: int, cpu: float, mem_gib: float) -> float:
    p = prices(cfg)
    if os.environ.get("DRUMS_RL_PLATFORM") == "gpu-box":
        return float(p.get("box_usd_per_hour") or 0)
    # the longest GPU name that matches wins ("H100" must not price an "H100 NVL" a longer key names)
    gpu_keys = sorted((k for k, v in p.items() if isinstance(v, (int, float)) and k.isupper() and k in gpu_name.upper()), key=len, reverse=True)
    rate = float(p[gpu_keys[0]]) if gpu_keys else None
    if rate is None and gpus:
        raise ValueError(f"no price for GPU {gpu_name!r} in [prices]; add it (USD per GPU-hour)")
    hourly = gpus * (rate or 0) + cpu * float(p["cpu_core_hour"]) + mem_gib * float(p["memory_gib_hour"])
    return hourly * region_multiplier(cfg["gpus"].get("region") or "")


def memory_used_gib() -> float | None:
    """This container's memory in use (cgroup v2 memory.current, else v1 usage), or None when it cannot be read."""
    for f in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            return int(Path(f).read_text().strip()) / 2**30
        except (OSError, ValueError):
            continue
    return None


def read_ledger(path: Path) -> dict:
    """attempt id -> its last heartbeat."""
    out: dict = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["attempt"]] = row
    return out


def spent(path: Path, what: str | None = None) -> tuple[float, float]:
    """(USD, hours) over all attempts in the ledger, or only those of one kind (smoke, train, ...)."""
    usd = hours = 0.0
    for row in read_ledger(path).values():
        if what and row["what"] != what:
            continue
        h = max(0.0, row["t"] - row["t0"]) / 3600
        # an attempt that accrued its cost beat by beat (memory as billed) says so; older rows: hours x rate
        usd += float(row["usd"]) if "usd" in row else h * row["usd_per_h"]
        hours += h
    return usd, hours


def gpu_info() -> tuple[str, int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=60).stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        out = []
    return (out[0].strip() if out else "none"), len(out)


class Meter:
    """Writes a heartbeat for this attempt to the ledger every `every_s` and, when given limits, calls stop() once the
    ledger's total spend reaches budget.usd or this kind's hours reach budget.hours."""

    def __init__(self, cfg: dict, what: str, cpu: float, mem_gib: float, limits: bool = False, every_s: float = 60.0):
        self.cfg, self.what, self.limits, self.every_s = cfg, what, limits, every_s
        self.path = runs_dir() / "spend.jsonl"
        self.gpu, self.gpus = gpu_info()
        self.mem_request = float(mem_gib)
        # Modal bills memory as the larger of the request and what the container uses: the meter does the same, beat by
        # beat. Where usage cannot be read, the request times [prices] memory_margin.
        self.mem_rate = float(prices(cfg).get("memory_gib_hour", 0)) * region_multiplier(cfg["gpus"].get("region") or "")
        self.base_per_h = usd_per_hour(cfg, self.gpu, self.gpus, cpu, 0)
        self.margin = float(cfg["prices"].get("memory_margin", 1.0) or 1.0)
        now = time.time()
        self.row = {"attempt": f"{what}-{int(now)}-{os.getpid()}-{uuid.uuid4().hex[:6]}", "what": what, "gpu": self.gpu,
                    "gpus": self.gpus, "t0": now, "t": now, "usd": 0.0, "mem_gib": self.mem_request,
                    "usd_per_h": usd_per_hour(cfg, self.gpu, self.gpus, cpu, mem_gib)}
        self._last = now
        self.reason: str | None = None
        self._stop = threading.Event()
        self.on_limit = None

    def billed_mem_gib(self) -> float:
        if os.environ.get("DRUMS_RL_PLATFORM") == "gpu-box":
            return self.mem_request                  # a box costs box_usd_per_hour whatever it uses
        used = memory_used_gib()
        return max(self.mem_request, used) if used is not None else self.mem_request * self.margin

    def beat(self) -> None:
        now = time.time()
        mem = self.billed_mem_gib()
        rate = self.base_per_h + (0.0 if os.environ.get("DRUMS_RL_PLATFORM") == "gpu-box" else mem * self.mem_rate)
        self.row["usd"] = round(float(self.row["usd"]) + max(0.0, now - self._last) / 3600 * rate, 6)
        self.row["mem_gib"] = round(max(float(self.row["mem_gib"]), mem), 1)
        self.row["usd_per_h"] = round(rate, 4)
        self._last = now
        self.row["t"] = now
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(self.row) + "\n")

    def over(self) -> str | None:
        b = self.cfg["budget"]
        usd, _ = spent(self.path)
        _, hours = spent(self.path, self.what)
        if b.get("usd") and usd >= float(b["usd"]):
            return f"budget reached: {usd:.2f} of {float(b['usd']):.2f} USD"
        if b.get("hours") and hours >= float(b["hours"]):
            return f"time budget reached: {hours:.2f} of {float(b['hours']):.2f} h of {self.what}"
        return None

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            self.beat()
            if self.limits and self.reason is None:
                self.reason = self.over()
                if self.reason and self.on_limit:
                    print(f"[drums_rl] {self.reason}; stopping", flush=True)
                    self.on_limit()

    def __enter__(self):
        self.beat()
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.beat()


# --- processes --------------------------------------------------------------------------------------------------------

def child_env(offline: bool = True) -> dict:
    env = {**os.environ, "HF_HOME": str(weights_dir() / "hf"), "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    return env


def sh(cmd: list[str], check: bool = True, cwd: Path | None = None, offline: bool = True) -> int:
    print("$ " + " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=cwd or PRIME_RL, env=child_env(offline)).returncode
    if check and rc != 0:
        raise SystemExit(f"command failed with exit code {rc}: {' '.join(cmd)}")
    return rc


class Interrupted(BaseException):
    """SIGTERM or SIGINT reached the train command (`modal app stop`, a preemption, Ctrl-C)."""

    def __init__(self, signum: int):
        super().__init__(f"signal {signum}")
        self.signum = signum


# After SIGTERM the container has about 30 s before SIGKILL (Modal): prime-rl gets this long, then the desktops the rest.
SIGNAL_GRACE_S = 8.0


def run_stoppable(cmd: list[str], meter: Meter, watch=None) -> int:
    """Run cmd in its own process group; the meter's limit, or a stop signal the watch (StopWatch) sees, sends SIGTERM
    to the group, then SIGKILL after 120 s. A signal to this process (Interrupted) stops the group the same way with
    SIGNAL_GRACE_S instead of 120 s, then goes on up."""
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=PRIME_RL, env=child_env(), start_new_session=True)

    def stop(grace_s: float = 120.0):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        except ProcessLookupError:
            pass
    meter.on_limit = stop
    if watch is not None:
        watch.on_stop = stop
    try:
        return proc.wait()
    except Interrupted:
        stop(SIGNAL_GRACE_S)
        raise


def write_toml(text: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tomllib.loads(text)                      # never hand prime-rl a file that is not TOML
    path.write_text(text)
    return path


def tasks(split: str) -> tuple[list[str], Path]:
    src = runs_dir() / "tasks" / split
    if not (src / "tasks.jsonl").exists():
        raise SystemExit(f"{src}/tasks.jsonl is missing: run `prepare` first (it copies [tasks] {split} there)")
    out = runs_dir() / "tasks" / f"{split}-json"
    return explode_tasks(src, out), out


# --- commands ---------------------------------------------------------------------------------------------------------

def snapshot_dir(cfg: dict) -> Path:
    org_name = cfg["model"]["repo"].replace("/", "--")
    return weights_dir() / "hf" / "hub" / f"models--{org_name}" / "snapshots" / cfg["model"]["revision"]


def write_refs_main(snapshot: Path) -> Path:
    """snapshot_download(revision=<commit>) does not write refs/main; an offline lookup of the bare repo name (what vLLM
    and prime-rl do) then fails with LocalEntryNotFoundError although every file is there (D1 hit this)."""
    refs = snapshot.parent.parent / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(snapshot.name)
    return refs / "main"


def cmd_download(cfg: dict, a) -> None:
    repo, rev = cfg["model"]["repo"], cfg["model"].get("revision")
    if not rev:
        raise SystemExit("[model] revision: pin a commit (the HF API lists it), so every run reads the same weights")
    code = ("import sys; from huggingface_hub import snapshot_download; "
            f"print(snapshot_download({repo!r}, revision={rev!r}, cache_dir={str(weights_dir() / 'hf' / 'hub')!r}, max_workers=8))")
    out = subprocess.run([str(PRIME_RL / ".venv/bin/python"), "-c", code], env=child_env(offline=False), check=True,
                         capture_output=True, text=True).stdout.strip().splitlines()[-1]
    snap = Path(out)
    write_refs_main(snap)
    lines = []
    for f in sorted(snap.iterdir()):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(64 << 20), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {f.name}")
    (weights_dir() / "SHA256SUMS").write_text(f"# {repo} revision {rev}\n" + "\n".join(lines) + "\n")
    print((weights_dir() / "SHA256SUMS").read_text())


def cmd_check(cfg: dict, a) -> None:
    problem = image_pin_problem(cfg.get("image", {}).get("drums_verifiers", ""))
    if problem:
        sys.exit(problem)
    sh([str(PRIME_RL / ".venv/bin/python"), "-c", "import drums, drums_verifiers, drums_chat, prime_rl, transformers; "
        "print('imports ok:', drums_verifiers.__name__, prime_rl.__name__, transformers.__version__)"])
    sh([str(PRIME_RL / ".venv/bin/python"), "-c", "import os, drums; c = drums.connect(os.environ['DRUMS_URL'], "
        "os.environ['DRUMS_TOKEN']); print('Drums health:', str(c.health())[:300])"], check=False)
    if not snapshot_dir(cfg).is_dir():
        print(f"weights not downloaded yet ({snapshot_dir(cfg)}); run `download`", flush=True)
    ids, tdir = tasks("train")
    p = write_toml(render_train(cfg, ids, tdir), Path("/tmp/drums-rl/train.toml"))
    check_harness(p.read_text())
    sh(UV_RUN + ["rl", "@", str(p), "--dry-run", "--output-dir", "/tmp/drums-rl/dry", "--run.name", "check"])


HARNESS_CHECK = """
import json, sys
from drums_chat import DrumsChatConfig
h = {k: v for k, v in json.loads(sys.argv[1]).items() if k != "id"}
unknown = sorted(set(h) - set(DrumsChatConfig.model_fields))
if unknown:
    sys.exit(f"the installed drums-verifiers does not know env.agent.harness {unknown}; prime-rl would ignore them "
             "silently. Install a newer drums-verifiers ([image] drums_verifiers) or remove those lines")
DrumsChatConfig(**h)
print("harness settings ok:", h)
"""


def check_harness(toml_text: str) -> None:
    """prime-rl accepts unknown env.agent.harness keys without a word (seen with drums-verifiers 0.2.2 and the window keys),
    so the run would quietly use the default window. Refuse instead."""
    t = tomllib.loads(toml_text)
    for src in t.get("orchestrator", {}).get("train", {}).get("source", []) or t.get("source", []):
        h = (src.get("env", {}).get("agent", {}) or {}).get("harness") or {}
        if h.get("id", "drums-chat") == "drums-chat":
            sh([str(PRIME_RL / ".venv/bin/python"), "-c", HARNESS_CHECK, json.dumps(h)])


def gpu_kind(cfg: dict) -> tuple[float, float]:
    return float(cfg["gpus"]["cpu"]), float(cfg["gpus"]["memory_gib"])


def cmd_smoke(cfg: dict, a) -> None:
    ids, tdir = tasks("train")
    p = write_toml(render_train(cfg, ids, tdir, smoke=True), runs_dir() / "configs" / "smoke.toml")
    check_harness(p.read_text())
    with Meter(cfg, "smoke", *gpu_kind(cfg)) as m:
        rc = run_stoppable(UV_RUN + ["rl", "@", str(p), "--clean"], m)
    if rc != 0:
        raise SystemExit(f"smoke failed: rl exited {rc}; logs under {runs_dir() / (cfg['run']['name'] + '-smoke')}/logs")
    print("smoke passed: one step, one weight sync, one checkpoint", flush=True)


# --- reporting to the Drums console (a console training run's id in [drums] training_run_id) ----------------------

def http_json(method: str, url: str, token: str, body: dict | None, key: str | None = None, timeout: float = 30) -> tuple[int, dict | None]:
    """One JSON call with a bearer token: (HTTP status, reply) or (0, None) when nothing answered. Never raises, and
    nothing it prints or returns carries the token."""
    import urllib.error
    import urllib.request
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    if key:
        headers["Idempotency-Key"] = key
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:  # noqa: BLE001 - an error page that is not JSON
            return e.code, None
    except Exception:  # noqa: BLE001 - unreachable, timeout, TLS
        return 0, None


# prime-rl's file monitor: one JSON object per line; the rows with a `step` are its per-step training figures
TRAINER_METRICS = Path("monitors") / "file" / "metrics.jsonl"


def trainer_steps(run_dir: Path) -> dict[int, dict]:
    """prime-rl's own figures for each step it trained, from its file monitor (run_dir/monitors/file/metrics.jsonl):
    reward_mean is the mean reward of every episode scored for the step (train/agg/all), the number that shows what
    the policy does; prime-rl's step line prints the trained batch's mean instead (train/agg/effective: only groups
    with a reward signal, near 0.5 by construction), kept here as reward_mean_trained. zero_advantage_share is the
    share of the step's episodes dropped for having no signal (rollout/no_signal over rollout/attempts). A line still
    being written is skipped; a missing file is {}."""
    path = run_dir / TRAINER_METRICS
    out: dict[int, dict] = {}
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        step, mean = r.get("step"), r.get("train/agg/all/agent/reward/mean")
        if not isinstance(step, int) or not isinstance(mean, (int, float)):
            continue
        attempts, no_signal = r.get("rollout/attempts"), r.get("rollout/no_signal")
        row = {"reward_mean": float(mean)}
        if isinstance(r.get("train/agg/effective/agent/reward/mean"), (int, float)):
            row["reward_mean_trained"] = float(r["train/agg/effective/agent/reward/mean"])
        if isinstance(attempts, (int, float)) and attempts > 0:
            row["rollouts"] = int(attempts)
            if isinstance(no_signal, (int, float)):
                row["zero_advantage_share"] = min(1.0, max(0.0, float(no_signal) / float(attempts)))
        out[step] = row
    return out


# --- the run monitor (console: POST .../training-runs/<id>/monitor/records) -----------------------------------------
#
# The same records the Drums GPUs launcher sends (drums services/trainer monitor.py), so a run on your own compute gets
# the same monitor and report: one episode per scored attempt of drums-record.jsonl and one row per step prime-rl
# trained. This recipe has no online validation, so its episodes are split "train"; held-out tasks are never sent (the
# console refuses them too). An episode's policy_step is the newest step prime-rl had logged when the episode was first
# seen, the convention of the episode videos. What was sent is kept in <run dir>/monitor-sent.json, so a resumed
# attempt does not send it again (the console ignores repeats anyway). A 404 (an older console) turns sending off
# quietly; a 400 is logged once and that batch is not retried; nothing here ever stops training.
# Off for the managed recipe (the launcher sends that run's records, with its validation rounds) and with
# DRUMS_MONITOR_RECORDS=off.

MONITOR_PER_CALL = 200                  # contract MONITOR_LIMITS.episodesPerCall
MONITOR_TRANSCRIPT_MAX = 200
MONITOR_ARGS_MAX = 2000
MONITOR_EPISODE_ID = re.compile(r"^[A-Za-z0-9._:-]{1,80}$")
MONITOR_SPLITS = ("train", "validation")


def _mon_num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _mon_int(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 10_000 else None


def _mon_str(v, n: int):
    return v[:n] if isinstance(v, str) else None


def _mon_transcript_item(it) -> dict | None:
    if not isinstance(it, dict) or not isinstance(it.get("tool"), str) or not it["tool"]:
        return None
    out = {"tool": it["tool"][:80]}
    args = it.get("args")
    if isinstance(args, str):
        out["args"] = args[:MONITOR_ARGS_MAX]
    elif isinstance(args, dict):
        text = json.dumps(args, default=str)
        out["args"] = args if len(text) <= MONITOR_ARGS_MAX else text[:MONITOR_ARGS_MAX]
    for k, n in (("status", 40), ("text", 4000)):
        if isinstance(it.get(k), str):
            out[k] = it[k][:n]
    if _mon_num(it.get("latency_s")) is not None and 0 <= it["latency_s"] <= 86_400:
        out["latency_s"] = it["latency_s"]
    if _mon_num(it.get("t")) is not None:
        out["t"] = it["t"]
    if isinstance(it.get("adapted"), list):
        out["adapted"] = [str(a)[:40] for a in it["adapted"][:10]]
    return out


def monitor_episode(row: dict, split: str, policy_step: int) -> dict | None:
    """A record line as a monitor episode within the contract's limits (packages/contracts monitor.ts); None for a line
    that is no scored attempt (a cleanup row), an id the contract refuses, or any split but train and validation."""
    eid, task = row.get("episode_id"), row.get("task")
    if split not in MONITOR_SPLITS or not (isinstance(eid, str) and MONITOR_EPISODE_ID.match(eid)):
        return None
    if not (isinstance(task, str) and task) or not ("verdict" in row or ("valid" in row and "score" in row)):
        return None
    if str(row.get("split") or "").lower() in ("held_out", "heldout", "held-out"):
        return None
    reward = _mon_num(row.get("reward"))
    errors = [e[:500] if isinstance(e, str) else e if isinstance(e, dict) else str(e)[:500] for e in (row.get("errors") or [])[:50]]
    ep = {
        "episode_id": eid, "split": split, "policy_step": max(0, min(1_000_000, int(policy_step))), "task": task[:200],
        "t": _mon_num(row.get("t")),
        "valid": row.get("valid") if isinstance(row.get("valid"), bool) else None,
        "verdict": _mon_str(row.get("verdict"), 40),
        "failed_gates": [str(g)[:80] for g in (row.get("failed_gates") or [])[:20]],
        "score": _mon_num(row.get("score")),
        "checker_error": _mon_str(row.get("checker_error"), 500),
        "audit_flags": [str(g)[:80] for g in (row.get("audit_flags") or [])[:20]],
        "trusted": row.get("trusted") if isinstance(row.get("trusted"), bool) else None,
        "reward": reward if reward is not None and -1_000_000 <= reward <= 1_000_000 else None,
        "errors": errors,
        "turns": _mon_int(row.get("turns")),
        "actions": _mon_int(row.get("actions")),
        "stop": _mon_str(row.get("stop"), 40),
        "agent_s": _mon_num(row.get("agent_s")),
        "ready_s": _mon_num(row.get("ready_s")),
        "transcript": [x for x in (_mon_transcript_item(i) for i in (row.get("transcript") or [])[:MONITOR_TRANSCRIPT_MAX]) if x],
    }
    return {k: v for k, v in ep.items() if v is not None}


def monitor_records_on(cfg: dict) -> bool:
    """Off with DRUMS_MONITOR_RECORDS=off and for the managed recipe, whose launcher sends the run's records."""
    if os.environ.get("DRUMS_MONITOR_RECORDS", "on").lower() in ("off", "0", "false"):
        return False
    return Path(str(cfg["run"].get("recipe") or "")).name != "prime-rl-managed.toml"


class MonitorSender:
    """Builds and posts the run's monitor records; `post(body) -> (status, reply)` is http_json bound to the route."""

    def __init__(self, post, record: Path, run_dir: Path, sent_file: Path):
        self.post, self.record, self.run_dir, self.sent_file = post, record, run_dir, sent_file
        self.off = False
        self.refused_logged = False
        try:
            st = json.loads(sent_file.read_text())
        except (OSError, ValueError):
            st = {}
        self.sent_episodes: set[str] = set(st.get("episodes") or [])
        self.sent_steps: set[int] = {int(s) for s in st.get("steps") or [] if isinstance(s, int)}
        self.seen_at: dict[str, int] = {str(k): int(v) for k, v in (st.get("seen_at") or {}).items()}

    def _save(self) -> None:
        try:
            tmp = self.sent_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"episodes": sorted(self.sent_episodes), "steps": sorted(self.sent_steps),
                                       "seen_at": self.seen_at}))
            tmp.replace(self.sent_file)
        except OSError as e:
            print(f"[drums_rl] run monitor: could not keep what was sent ({type(e).__name__})", flush=True)

    def build(self, trained: dict[int, dict], now: str | None = None) -> tuple[list[dict], list[dict]]:
        newest = max(trained) if trained else 0
        episodes = []
        for row in read_records(self.record) if self.record.exists() else []:
            eid = row.get("episode_id")
            if not isinstance(eid, str) or eid in self.sent_episodes:
                continue
            step = self.seen_at.setdefault(eid, newest)
            ep = monitor_episode(row, "train", step)
            if ep:
                episodes.append(ep)
        t = now or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        steps = [{"step": n, "train_reward": trained[n]["reward_mean"], "t": t}
                 for n in sorted(trained) if n not in self.sent_steps and 0 <= n <= 1_000_000]
        return episodes, steps

    def send(self, trained: dict[int, dict]) -> str:
        """One round: "ok", "off" (404, or switched off), "refused" (a 400) or "retry" (anything else). Never raises."""
        if self.off:
            return "off"
        try:
            episodes, steps = self.build(trained)
            result = "ok"
            batches = [episodes[i:i + MONITOR_PER_CALL] for i in range(0, len(episodes), MONITOR_PER_CALL)] or [[]]
            for n, batch in enumerate(batches):
                rows = steps[:MONITOR_PER_CALL] if n == 0 else []
                if not batch and not rows:
                    continue
                code, out = self.post({"episodes": batch, "steps": rows})
                if code == 404:
                    self.off = True
                    return "off"
                if code == 400:
                    if not self.refused_logged:
                        msg = out.get("message") if isinstance(out, dict) else None
                        print(f"[drums_rl] run monitor refused records (not retried): {str(msg)[:200]}", flush=True)
                        self.refused_logged = True
                    result = "refused"
                elif not 200 <= code < 300:
                    print(f"[drums_rl] run monitor: {'unreachable' if code == 0 else code}; tried again later", flush=True)
                    self._save()
                    return "retry"
                self.sent_episodes.update(e["episode_id"] for e in batch)
                self.sent_steps.update(r["step"] for r in rows)
            self._save()
            return result
        except Exception as e:  # noqa: BLE001 - the monitor is advisory; training goes on
            print(f"[drums_rl] run monitor: {type(e).__name__}", flush=True)
            return "retry"


# --- episode videos (drums_verifiers/episodes.py writes the frames; the runner picks, uploads and deletes them) -------

EPISODE_BYTES_MAX = 2_400_000      # the console takes 2.5 MB of frames per episode
EPISODE_FRAMES_MAX = 120
EPISODES_KEPT_MAX = 200          # sampled episodes waiting on disk for their step


def read_episode(d: Path) -> dict | None:
    """A finished episode directory (meta.json written last) as {meta, frames, actions, width, height}; None while the
    episode runs. The action stored with frame k produced it, so it is what the model did after frame k-1."""
    try:
        meta = json.loads((d / "meta.json").read_text())
    except (OSError, ValueError):
        return None
    frames = sorted(d.glob("[0-9][0-9][0-9].webp"))
    if not frames:
        return None
    infos = []
    for f in frames:
        try:
            infos.append(json.loads(f.with_suffix(".json").read_text()))
        except (OSError, ValueError):
            infos.append({})
    t0 = next((i.get("t") for i in infos if isinstance(i.get("t"), (int, float))), None)
    actions = []
    for k in range(1, len(infos)):
        a, t = infos[k].get("action"), infos[k].get("t")
        row = {"action": a if isinstance(a, dict) else {"type": str(a or "action")}}
        if isinstance(t, (int, float)) and t0 is not None:
            row["t"] = round(max(0.0, t - t0), 3)
        actions.append(row)
    return {"dir": d, "meta": meta, "frames": frames, "actions": actions,
            "width": int(infos[0].get("width") or 960), "height": int(infos[0].get("height") or 540)}


def pick_episodes(episodes: list[dict]) -> list[tuple[str, dict]]:
    """Best, median and worst reward of a step's sample. An episode with no reward (dropped, errored) is never picked;
    fewer than three scored episodes give fewer picks."""
    scored = sorted((e for e in episodes if isinstance(e["meta"].get("reward"), (int, float))),
                    key=lambda e: (float(e["meta"]["reward"]), str(e["meta"].get("env"))))
    if not scored:
        return []
    out = [("best", scored[-1])]
    if len(scored) >= 2:
        out.append(("worst", scored[0]))
    if len(scored) >= 3:
        out.append(("median", scored[(len(scored) - 1) // 2]))
    return out


def fit_frames(sizes: list[int], max_bytes: int = EPISODE_BYTES_MAX, max_frames: int = EPISODE_FRAMES_MAX) -> list[int]:
    """Indices of the frames to send: all of them, or the most evenly spaced ones (first and last kept) that fit."""
    n = len(sizes)
    for k in range(min(n, max_frames), 1, -1):
        keep = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
        if sum(sizes[i] for i in keep) <= max_bytes:
            return keep
    return [0] if n and sizes[0] <= max_bytes else []


def episode_body(step: int, pick: str, e: dict, sampled: int) -> dict | None:
    """The console's episode report (POST .../training-runs/<id>/episodes) for one picked episode, or None when no
    frame fits."""
    keep = fit_frames([f.stat().st_size for f in e["frames"]])
    if not keep:
        return None
    m = e["meta"]
    reward = m.get("reward")
    return {
        "step": step, "task": str(m.get("task") or ""), "episode_ref": re.sub(r"[^A-Za-z0-9._:-]", "-", str(m.get("env") or m.get("episode_id")))[:80],
        "pick": pick, "sampled": sampled, "reward": reward, "passed": None if reward is None else float(reward) >= 1.0,
        "frame_type": "image/webp", "width": min(960, e["width"]), "height": min(960, e["height"]), "frame_ms": 700,
        "frames": [base64.b64encode(e["frames"][i].read_bytes()).decode() for i in keep],
        # after a kept frame, what the model did next (the first action until the next kept frame)
        "actions": [e["actions"][i] for i in keep if i < len(e["actions"])],
    }


def run_label(cfg: dict) -> str | None:
    """The label every desktop of a console training run carries, from the train command and its side commands
    (scan, evaluate) alike: `[drums] run_label` when set, else run-<first 8 of the console run id>. The console counts a
    run's desktops by the labels of its trainer runs (training_run_labels), so a side command's desktops count only when
    they carry the same label as the train command's gateway run. None without a training run."""
    explicit = str(cfg.get("drums", {}).get("run_label") or "").strip()
    if explicit:
        return explicit[:120]
    run_id = str(cfg.get("drums", {}).get("training_run_id") or os.environ.get("DRUMS_TRAINING_RUN_ID") or "").strip()
    return f"run-{run_id.replace('-', '')[:8]}" if run_id else None


class side_command_label:
    """`with side_command_label(cfg):` around a scan or an evaluation: its desktops carry the run's label (run_label),
    sent by drums_verifiers.sdk as X-Drums-Run-Label on every create, so they are metered to the console run. Opens no
    gateway run (a run opened here and never heartbeated would be marked lost and stop the later train). Only for
    desktops from the gateway the run reports to; a no-op without a training run."""

    def __init__(self, cfg: dict):
        self.label = run_label(cfg)
        report = (os.environ.get("DRUMS_REPORT_URL") or os.environ.get("DRUMS_URL") or "").rstrip("/")
        desktops = (os.environ.get("DRUMS_URL") or "").rstrip("/")
        self.on = bool(self.label and desktops and desktops == report)
        self._prev: str | None = None

    def __enter__(self):
        if self.on:
            self._prev = os.environ.get("DRUMS_RUN_LABEL")
            os.environ["DRUMS_RUN_LABEL"] = self.label
            print(f"[drums_rl] this command's desktops carry the run label {self.label}", flush=True)
        return self

    def __exit__(self, *exc):
        if self.on:
            if self._prev is None:
                os.environ.pop("DRUMS_RUN_LABEL", None)
            else:
                os.environ["DRUMS_RUN_LABEL"] = self._prev
        return False


class Reporter:
    """Opens a gateway trainer run linked to the console training run, heartbeats the last complete checkpoint's step
    and prime-rl's own per-step figures (trainer_steps; before the first step, the newest scored traces) once a minute, and closes it when the train command ends cleanly.
    A crash does not close it: the retry opens with the same Idempotency-Key, gets the same run back and goes on; a
    trainer that never comes back is marked lost by the gateway. Off when there is no training_run_id. The URL and key
    are DRUMS_REPORT_URL / DRUMS_REPORT_TOKEN (default DRUMS_URL / DRUMS_TOKEN: a Drums gateway URL and API key); a
    reporting failure is printed and never stops training.

    With `[drums] console_api` (the console writes it: https://<console>/api/w/<workspace>/projects/<project>), every
    complete checkpoint is also reported to the console run (POST .../training-runs/<id>/checkpoints: its step, that
    step's mean reward over all its episodes as prime-rl logged it, and where the weights are), so it can be deployed. The key needs training:write
    (DRUMS_CONSOLE_TOKEN, default the report token)."""

    def __init__(self, cfg: dict, run_dir: Path, record: Path, every_s: float = 60.0):
        self.run_id = cfg["drums"].get("training_run_id") or os.environ.get("DRUMS_TRAINING_RUN_ID") or ""
        self.url = (os.environ.get("DRUMS_REPORT_URL") or os.environ.get("DRUMS_URL") or "").rstrip("/")
        self.token = os.environ.get("DRUMS_REPORT_TOKEN") or os.environ.get("DRUMS_TOKEN") or ""
        self.console = (os.environ.get("DRUMS_CONSOLE_API") or cfg["drums"].get("console_api") or "").rstrip("/")
        self.console_token = os.environ.get("DRUMS_CONSOLE_TOKEN") or self.token
        self.cfg, self.run_dir, self.record, self.every_s = cfg, run_dir, record, every_s
        self.id: str | None = None
        self.ended: str | None = None           # set when the gateway says the run has ended (StopWatch reads it)
        self._step_base: dict[int, int] = {}
        self.steps_sent: set[int] = set()       # trainer steps the gateway has (each is sent once: a re-send resets its time)
        self.checkpoints_sent: set[int] = set()
        self._tries: dict[int, int] = {}
        self._stop = threading.Event()
        self._lock = threading.Lock()
        on = str(cfg["drums"].get("episode_videos", True)).lower() not in ("false", "0", "off") and \
            os.environ.get("DRUMS_EPISODE_VIDEOS", "on").lower() not in ("off", "0", "false")
        self.episodes_dir: Path | None = (run_dir / "episodes") if on else None
        self.episodes_on = False                # set once the console says this run records
        self.episode_steps: set[int] = set()    # trainer steps whose episodes were handled
        self.episodes_sent = 0
        # [run] release_after_s: the gateway closes this run's desktops when it hears nothing for this long (0: its
        # default, 30 min). A small heartbeat goes every release_after_s / 6 so a live trainer never comes close.
        self.monitor: MonitorSender | None = None
        if self.run_id and self.console and self.console_token and monitor_records_on(cfg):
            url = f"{self.console}/training-runs/{self.run_id}/monitor/records"
            self.monitor = MonitorSender(lambda body: http_json("POST", url, self.console_token, body, timeout=60),
                                         record, run_dir, run_dir / "monitor-sent.json")
        self.release_after_s = int(cfg["run"].get("release_after_s", RELEASE_AFTER_S) or 0)
        self.alive_every_s = max(5.0, self.release_after_s / 6) if self.release_after_s else 0.0

    def _call(self, method: str, path: str, body: dict, key: str | None = None) -> dict | None:
        code, out = http_json(method, self.url + path, self.token, body, key)
        if 200 <= code < 300:
            return out or {}
        if code in (402, 403, 409) and method == "PATCH" and isinstance(out, dict):
            # the gateway refuses a heartbeat of a run that has ended (409 invalid_state, details.status) or over a cap
            st = (out.get("details") or {}).get("status") if isinstance(out.get("details"), dict) else None
            if st or out.get("code") in STOP_CODES:
                self.ended = f"the gateway answered the heartbeat with {code} {out.get('code') or ''}".rstrip() + \
                    (f": the trainer run is {st}" if st else "")
        # never stop training for a report; never print the token
        print(f"[drums_rl] report {method} {path.split('/')[2] if path.count('/') > 1 else path}: {'unreachable' if code == 0 else code}", flush=True)
        return None

    def progress(self) -> dict:
        """The heartbeat. With prime-rl's per-step figures (trainer_steps), every trained step not sent yet, and the
        newest one as the run's last reward and zero-advantage share. Before the first step (or without the file
        monitor), one row for the current step: the mean reward of the newest scored traces, which mixes steps."""
        last = latest_complete(self.run_dir)
        rows = read_records(self.record) if self.record.exists() else []
        out = {"step": (step_number(last) or 0) if last else 0, "rollouts_total": len(rows)}
        trained = trainer_steps(self.run_dir)
        if trained:
            newest = trained[max(trained)]
            out["last_reward_mean"] = newest["reward_mean"]
            if "zero_advantage_share" in newest:
                out["last_zero_advantage_share"] = newest["zero_advantage_share"]
            desktops = int(self.cfg["tasks"]["desktops"])
            out["steps"] = [{"step": n, "desktops_provisioned": desktops,
                             **{k: v for k, v in trained[n].items() if k in ("reward_mean", "zero_advantage_share", "rollouts")}}
                            for n in sorted(trained) if n not in self.steps_sent]
            if not out["steps"]:
                del out["steps"]
            return out
        rewards = [float(r["reward"]) for r in rows[-256:] if r.get("reward") is not None]
        # rollouts scored since this step's checkpoint (or the start): the first report that sees a step remembers the
        # total, so a step's row counts its own attempts
        since = self._step_base.setdefault(out["step"], len(rows) if self._step_base else 0)
        if rewards:
            out["steps"] = [{"step": out["step"], "reward_mean": sum(rewards) / len(rewards), "rollouts": len(rows) - since,
                             "desktops_provisioned": int(self.cfg["tasks"]["desktops"])}]
        return out

    def _recent_reward_mean(self) -> float | None:
        rows = read_records(self.record) if self.record.exists() else []
        rewards = [float(r["reward"]) for r in rows[-256:] if r.get("reward") is not None]
        return sum(rewards) / len(rewards) if rewards else None

    def _send(self, method: str, path: str, body: dict) -> None:
        """A heartbeat or the close. prime-rl's steps in it count as sent once the gateway took them."""
        if self._call(method, path, body) is not None:
            trained = trainer_steps(self.run_dir)
            self.steps_sent.update(s["step"] for s in body.get("steps") or [] if s["step"] in trained)

    def artifact_uri(self, step_dir: Path) -> str:
        """Where a checkpoint is, as the customer reaches it: modal://<runs volume>/<path> on Modal, else
        DRUMS_RL_ARTIFACT_PREFIX (run.sh sets file://<host><runs dir>) + the path under the runs directory."""
        rel = step_dir.resolve().relative_to(runs_dir().resolve()).as_posix()
        if os.environ.get("DRUMS_RL_PLATFORM") == "modal":
            return f"modal://{self.cfg.get('modal', {}).get('runs_volume', 'drums-rl-runs')}/{rel}"
        prefix = os.environ.get("DRUMS_RL_ARTIFACT_PREFIX") or f"file://{runs_dir().resolve().as_posix()}"
        return f"{prefix.rstrip('/')}/{rel}"

    def report_checkpoints(self) -> list[int]:
        """Report every complete checkpoint not reported yet, oldest first. A step the console refuses (409: the run
        has ended, or the step is stored elsewhere) or that failed 3 times is not tried again. Returns the steps sent."""
        if not (self.run_id and self.console and self.console_token):
            return []
        with self._lock:
            ckpt = self.run_dir / "checkpoints"
            steps = sorted((step_number(p), p) for p in ckpt.glob("step_*") if step_number(p) is not None) if ckpt.is_dir() else []
            trained = trainer_steps(self.run_dir)
            recent = None if trained else self._recent_reward_mean()
            sent = []
            for n, p in steps:
                if n in self.checkpoints_sent or not complete(p):
                    continue
                # the step's own mean reward from prime-rl; without its file monitor, the newest traces' mean
                mean = trained[n]["reward_mean"] if n in trained else recent
                body = {"step": n, "artifact_uri": self.artifact_uri(p), "metrics": {} if mean is None else {"reward_mean": mean}}
                code, _ = http_json("POST", f"{self.console}/training-runs/{self.run_id}/checkpoints", self.console_token, body)
                tries = self._tries[n] = self._tries.get(n, 0) + 1
                if 200 <= code < 300:
                    self.checkpoints_sent.add(n)
                    sent.append(n)
                    print(f"[drums_rl] reported checkpoint step {n} to the Drums console", flush=True)
                else:
                    print(f"[drums_rl] report checkpoint step {n}: {'unreachable' if code == 0 else code}", flush=True)
                    if code in (400, 403, 404, 409) or tries >= 3:
                        self.checkpoints_sent.add(n)        # not retried: the answer will not change
            return sent

    def __enter__(self):
        self.start_episodes()
        if not (self.run_id and self.url and self.token):
            if self.episodes_on or self.monitor is not None:
                threading.Thread(target=self._loop, daemon=True).start()
            return self
        r = self.cfg["run"]
        body = {"kind": "training", "name": f"{r['name']} ({self.cfg['model']['repo']})"[:120], "training_run_id": self.run_id,
                "model": self.cfg["model"]["repo"], "trainer": "prime-rl", "total_steps": int(r["max_steps"]),
                "desktops_provisioned": int(self.cfg["tasks"]["desktops"]), "label": run_label(self.cfg),
                "config": {"revision": self.cfg["model"].get("revision"), "drums_verifiers": self.cfg.get("image", {}).get("drums_verifiers")}}
        if self.release_after_s:
            body["release_after_s"] = self.release_after_s
        opened = self.open(body)
        self.id = (opened or {}).get("id")
        if self.id:
            print(f"[drums_rl] reporting to Drums as trainer run {self.id}", flush=True)
            self._tag_desktops((opened or {}).get("label"))
            threading.Thread(target=self._loop, daemon=True).start()
            if self.alive_every_s:
                threading.Thread(target=self._alive, daemon=True).start()
        return self

    def open(self, body: dict) -> dict | None:
        """POST /v1/runs. The key is fixed per console run, so a retried attempt (a crash, a preemption) gets the same
        trainer run back and goes on. When that run has ended meanwhile (marked lost: the attempt was away longer than
        release_after_s), the next key in the chain opens a new run for the same console run; the chain is
        deterministic, so a retry of that attempt finds its run again."""
        key = f"drums-rl-{self.run_id}"
        opened = None
        for _ in range(8):
            opened = self._call("POST", "/v1/runs", body, key=key)
            if not opened or opened.get("status") in (None, "running") or not opened.get("id"):
                return opened
            print(f"[drums_rl] trainer run {opened['id']} has ended ({opened.get('status')}); opening a new one", flush=True)
            key = f"drums-rl-{self.run_id}-after-{str(opened['id'])[:8]}"
        return opened

    def _alive(self) -> None:
        """An empty heartbeat every alive_every_s: the run's liveness, apart from the progress loop (which also uploads
        checkpoints and episode videos and can take minutes)."""
        while not self._stop.wait(self.alive_every_s):
            if self.id and not self.ended:
                self._call("PATCH", f"/v1/runs/{self.id}", {})

    def _tag_desktops(self, label: str | None) -> None:
        """The desktops prime-rl's env workers create belong to this run: they are child processes, so they learn the run
        from the environment (drums_verifiers.sdk sends X-Drums-Run-Id / X-Drums-Run-Label on every create). Only when
        the desktops come from the gateway the run was opened on; a run reported elsewhere says nothing about them."""
        desktops = (os.environ.get("DRUMS_URL") or "").rstrip("/")
        if desktops and desktops == self.url:
            os.environ["DRUMS_RUN_ID"] = self.id or ""
            if label:
                os.environ["DRUMS_RUN_LABEL"] = str(label)[:120]

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            if self.id:
                self._send("PATCH", f"/v1/runs/{self.id}", self.progress())
            self.report_checkpoints()
            self.report_episodes()
            self.report_monitor()

    def report_monitor(self) -> str:
        """The run monitor's records (MonitorSender); "off" without a console run."""
        if self.monitor is None:
            return "off"
        with self._lock:
            return self.monitor.send(trainer_steps(self.run_dir))

    def start_episodes(self) -> bool:
        """Episode videos: ask the console whether this run records (the customer can turn it off on the run page),
        and if so tell the env workers where to keep sampled frames (DRUMS_EPISODE_FRAMES; they are child processes
        started after this). Off without the console, when switched off in the config or DRUMS_EPISODE_VIDEOS=off, or
        when the console says no or does not answer."""
        if not (self.episodes_dir and self.run_id and self.console and self.console_token):
            return False
        code, out = http_json("GET", f"{self.console}/training-runs/{self.run_id}/recording", self.console_token, None)
        if not (200 <= code < 300 and (out or {}).get("record_episodes") is True):
            print(f"[drums_rl] episode videos off for this run ({'the console said so' if 200 <= code < 300 else 'unreachable' if code == 0 else code})", flush=True)
            return False
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        (self.episodes_dir / "OFF").unlink(missing_ok=True)
        os.environ["DRUMS_EPISODE_FRAMES"] = str(self.episodes_dir)
        os.environ["DRUMS_EPISODE_SAMPLE"] = str(self.cfg["drums"].get("episode_sample", os.environ.get("DRUMS_EPISODE_SAMPLE", "0.06")))
        self.episodes_on = True
        print(f"[drums_rl] episode videos on: sampling {os.environ['DRUMS_EPISODE_SAMPLE']} of rollouts", flush=True)
        return True

    def stop_episodes(self, why: str) -> None:
        """Stop recording: the env workers see OFF and write nothing more; every kept frame is deleted."""
        self.episodes_on = False
        if self.episodes_dir and self.episodes_dir.is_dir():
            (self.episodes_dir / "OFF").write_text(why[:200])
            for d in self.episodes_dir.iterdir():
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)
        print(f"[drums_rl] episode videos stopped: {why}", flush=True)

    def report_episodes(self) -> int:
        """When prime-rl has logged a new step, the episodes that finished since the last one are that step's sample:
        the best, median and worst reward are uploaded and every sampled episode's frames are deleted. Returns how many
        were sent. A refusal is not retried; `recording_off` stops recording for the run."""
        if not (self.episodes_on and self.episodes_dir):
            return 0
        with self._lock:
            new = [n for n in trainer_steps(self.run_dir) if n not in self.episode_steps]
            if not new:
                # no step yet (or no file monitor): keep at most EPISODES_KEPT_MAX sampled episodes on disk
                dirs = sorted((d for d in self.episodes_dir.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
                for d in dirs[:max(0, len(dirs) - EPISODES_KEPT_MAX)]:
                    shutil.rmtree(d, ignore_errors=True)
                return 0
            step = max(new)
            self.episode_steps.update(new)
            done = [e for e in (read_episode(d) for d in sorted(self.episodes_dir.iterdir()) if d.is_dir()) if e]
            sent = 0
            try:
                for pick, e in pick_episodes(done):
                    body = episode_body(step, pick, e, len(done))
                    if body is None:
                        continue
                    code, out = http_json("POST", f"{self.console}/training-runs/{self.run_id}/episodes", self.console_token, body, timeout=60)
                    if 200 <= code < 300:
                        sent += 1
                        continue
                    reason = ((out or {}).get("details") or {}).get("reason")
                    print(f"[drums_rl] report episode of step {step}: {'unreachable' if code == 0 else code}{f' ({reason})' if reason else ''}", flush=True)
                    if code == 409 and reason == "recording_off":
                        self.stop_episodes("the run's recording was turned off on the run page")
                        return sent
            finally:
                for e in done:
                    shutil.rmtree(e["dir"], ignore_errors=True)
            self.episodes_sent += sent
            if sent:
                print(f"[drums_rl] reported {sent} episode video(s) of step {step} ({len(done)} sampled)", flush=True)
            return sent

    def close(self, status: str, reason: str) -> None:
        self._stop.set()
        self.report_episodes()                      # the last step's episodes, before the console run ends
        self.report_monitor()                       # and the last records
        if self.id:
            self.report_checkpoints()               # the last checkpoint, before the console run ends
            self._send("POST", f"/v1/runs/{self.id}/close", {**self.progress(), "status": status, "reason": reason[:500]})

    def __exit__(self, *exc):
        self._stop.set()
        if self.episodes_on and os.environ.get("DRUMS_EPISODE_FRAMES") == str(self.episodes_dir):
            os.environ.pop("DRUMS_EPISODE_FRAMES", None)
        if self.id and os.environ.get("DRUMS_RUN_ID") == self.id:
            os.environ.pop("DRUMS_RUN_ID", None)
            os.environ.pop("DRUMS_RUN_LABEL", None)
        return False


# --- desktops held by the env workers ---------------------------------------------------------------------------------
#
# An attempt hard-stopped at 01:20Z left 32 desktops leased (about 22 min of their idle lease to go) until they were
# deleted by hand. Now the env workers write every desktop they open and close to DESKTOPS_FILE
# (drums_verifiers.taskset.Ledger), and the train command deletes what is still open whenever it stops: a clean end,
# a stop signal from Drums, a crash of prime-rl, SIGTERM (`modal app stop`, a preemption). A SIGKILL leaves them to the
# gateway: with release_after_s it closes the desktops of a run it has not heard from for that long.

DESKTOPS_FILE = "drums-desktops.jsonl"
RELEASE_AFTER_S = 120                   # [run] release_after_s default; 0 leaves the gateway's 30 min


def live_desktops(path: Path) -> list[str]:
    """The desktop ids opened in the file and not closed, in the order they were opened."""
    live: dict[str, None] = {}
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue                    # a line cut by a kill
        i = str(row.get("id") or "")
        if not i:
            continue
        if row.get("op") == "open":
            live[i] = None
        elif row.get("op") == "close":
            live.pop(i, None)
    return list(live)


def release_desktops(path: Path, why: str, budget_s: float = 20.0) -> dict:
    """Delete every desktop still open in the desktops file (DELETE /v1/computers/<id> on DRUMS_URL, in parallel, within
    budget_s). A desktop already gone (404, 410) counts as released. Each release is written back as a close, so a
    second call does nothing. Never raises."""
    from concurrent.futures import ThreadPoolExecutor
    ids = live_desktops(path)
    if not ids:
        return {"released": 0, "failed": 0}
    url = (os.environ.get("DRUMS_URL") or "").rstrip("/")
    token = os.environ.get("DRUMS_TOKEN") or ""
    if not (url and token):
        log_error(f"{len(ids)} desktop(s) still open ({why}) and no DRUMS_URL/DRUMS_TOKEN to close them")
        return {"released": 0, "failed": len(ids)}
    t0 = time.monotonic()

    def close(i: str) -> bool:
        delay = 0.25
        while True:
            left = budget_s - (time.monotonic() - t0)
            if left <= 1:
                return False
            code, _ = http_json("DELETE", f"{url}/v1/computers/{urllib_quote(i)}", token, None, timeout=min(10.0, left))
            if 200 <= code < 300 or code in (404, 410):
                return True
            if code not in (0, 429) and code < 500:
                return False                # refused (401, 403, ...): asking again does not change it
            time.sleep(min(delay, max(0.0, left - 1)))  # unreachable, overloaded, 5xx: again while the budget lasts
            delay = min(2.0, delay * 2)
    with ThreadPoolExecutor(max_workers=min(32, len(ids))) as ex:
        ok = list(ex.map(close, ids))
    done = [i for i, k in zip(ids, ok) if k]
    if done:
        data = "".join(json.dumps({"op": "close", "id": i, "t": round(time.time(), 3), "by": "drums_rl"}) + "\n" for i in done)
        try:
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    data = "\n" + data         # after a line cut by a kill, start a new one
            fd = os.open(path, os.O_WRONLY | os.O_APPEND)
            try:
                os.write(fd, data.encode())
            finally:
                os.close(fd)
        except OSError:
            pass
    out = {"released": len(done), "failed": len(ids) - len(done)}
    msg = f"closed {len(done)} of {len(ids)} desktop(s) still open ({why}) in {time.monotonic() - t0:.1f} s"
    if out["failed"]:
        log_error(msg + f"; {out['failed']} could not be closed now (Drums closes them when this run's lease ends)")
    else:
        print(f"[drums_rl] {msg}", flush=True)
    return out


def urllib_quote(s: str) -> str:
    import urllib.parse
    return urllib.parse.quote(s, safe="")


# --- stop signals from Drums ------------------------------------------------------------------------------------------
#
# The console run reached its USD cap at 15:46:52Z; Drums cancelled it and refused every new desktop with 403
# budget_exceeded. Nothing here read either signal: prime-rl kept sampling episodes that failed at the create, logged
# as WARNING, and 8 x H200 stayed busy for 1 h 48 min until the ledger's own budget stopped them (about $86 for nothing).
# Now the train command watches for them and ends the run cleanly (StopWatch).

# Refusals that waiting does not lift (the same set as drums_verifiers.taskset.STOP_CODES)
STOP_CODES = frozenset({"budget_exceeded", "workspace_budget_exceeded", "credits_required",
                        "run_cancelled", "run_stopped", "run_ended"})
# A console training run in one of these has ended: the trainer must not go on
CONSOLE_ENDED = frozenset({"cancelled", "failed", "completed", "lost", "stopped"})
STOP_FILE = "drums-stop.json"
HTTP_4XX = re.compile(r"server HTTP (4\d\d)\b")


def log_error(msg: str) -> None:
    """An ERROR line on stderr (Modal shows stderr as an error); never carries a token."""
    print(f"ERROR [drums_rl] {msg}", file=sys.stderr, flush=True)


def create_refusal(row: dict) -> tuple[int, str | None] | None:
    """(HTTP status, code) of a record row whose episode failed because its desktop create or fork was refused with
    a 4xx (408 and 429 excepted), else None. Rows from drums-verifiers with the breaker carry `refused`; older ones only
    the error text ("DrumsError: server HTTP 403: ...")."""
    if row.get("episode_failed") not in ("create", "fork"):
        return None
    ref = row.get("refused")
    if isinstance(ref, dict) and isinstance(ref.get("status"), int):
        return ref["status"], ref.get("code") if isinstance(ref.get("code"), str) else None
    m = HTTP_4XX.search(str(row.get("error") or ""))
    if m and int(m.group(1)) not in (408, 429):
        return int(m.group(1)), None
    return None


def checkpoint_in_progress(run_dir: Path) -> Path | None:
    """The newest step dir under checkpoints/ when it is not complete yet: the trainer is writing it."""
    ckpt = run_dir / "checkpoints"
    steps = sorted((step_number(p), p) for p in ckpt.glob("step_*") if step_number(p) is not None) if ckpt.is_dir() else []
    return steps[-1][1] if steps and not complete(steps[-1][1]) else None


class StopWatch:
    """Watches, while prime-rl runs, for the signals that end a run from outside, and stops it at the first one:

    - the stop file the env workers write ($DRUMS_STOP_FILE: a create refused with a stop code, or their own breaker);
    - the record: a desktop create refused with a stop code (budget_exceeded, workspace_budget_exceeded,
      credits_required, run_cancelled, run_stopped), or [drums] refused_creates_max (default 8) creates in a row
      refused with any 4xx (the circuit breaker; works with drums-verifiers images older than the stop file too);
    - the console run (GET .../training-runs/<id>/status, else .../training-runs/<id>) no longer running: cancelled
      at its cap or by someone, failed, completed;
    - the gateway refusing the heartbeat because the trainer run has ended.

    Stopping: if a checkpoint is being written it waits for it (up to [run] stop_grace_s, default 180 s), then calls
    on_stop (SIGTERM to prime-rl's process group). The train command then reports the reason and returns normally,
    so Modal does not retry and the GPUs are released."""

    def __init__(self, cfg: dict, run_dir: Path, record: Path, rep: "Reporter | None" = None, every_s: float = 5.0,
                 console_every_s: float = 30.0):
        d = cfg["drums"]
        self.limit = max(1, int(d.get("refused_creates_max", 8)))
        self.grace_s = float(cfg["run"].get("stop_grace_s", 180))
        self.run_dir, self.record, self.rep = run_dir, record, rep
        self.stop_file = run_dir / STOP_FILE
        self.every_s, self.console_every_s = every_s, console_every_s
        self.run_id = d.get("training_run_id") or os.environ.get("DRUMS_TRAINING_RUN_ID") or ""
        self.console = (os.environ.get("DRUMS_CONSOLE_API") or d.get("console_api") or "").rstrip("/")
        self.console_token = os.environ.get("DRUMS_CONSOLE_TOKEN") or os.environ.get("DRUMS_REPORT_TOKEN") or \
            os.environ.get("DRUMS_TOKEN") or ""
        self._console_on = bool(self.run_id and self.console and self.console_token)
        self._console_path = "/status"
        self._console_at = 0.0
        self._offset = 0
        self._partial = b""
        self.refused = 0
        self.reason: str | None = None
        self.status = "cancelled"               # how the trainer run is closed: cancelled, or failed for the breaker
        self.on_stop = None
        self._stop = threading.Event()
        self._fired = threading.Event()

    # -- the signals --

    def console_status(self) -> tuple[str, str] | None:
        """(status, reason) of the console run, or None when it cannot be read. The /status read needs training:write
        (the trainer key has it); an older console without it is read through the run itself (projects:read). A key
        that may read neither turns the poll off, said once."""
        if not self._console_on:
            return None
        base = f"{self.console}/training-runs/{self.run_id}"
        code, out = http_json("GET", base + self._console_path, self.console_token, None, timeout=15)
        if code in (404, 405) and self._console_path:
            self._console_path = ""
            code, out = http_json("GET", base, self.console_token, None, timeout=15)
        if code in (401, 403, 404):
            self._console_on = False
            print(f"[drums_rl] the console run's status cannot be read ({code}); watching the desktops and the gateway only", flush=True)
            return None
        if not (200 <= code < 300) or not isinstance(out, dict) or not isinstance(out.get("status"), str):
            return None
        return out["status"], str(out.get("status_reason") or "")

    def _from_console(self, force: bool = False) -> str | None:
        now = time.monotonic()
        if not force and now - self._console_at < self.console_every_s:
            return None
        self._console_at = now
        st = self.console_status()
        if st and st[0] in CONSOLE_ENDED:
            return f"the Drums console run is {st[0]}" + (f": {st[1][:400]}" if st[1] else "")
        return None

    def _from_file(self) -> str | None:
        if not self.stop_file.exists():
            return None
        try:
            row = json.loads(self.stop_file.read_text())
        except (OSError, ValueError):
            return "the env workers wrote a stop signal"
        if not row.get("stop_code"):
            self.status = "failed"
        return str(row.get("reason") or "the env workers wrote a stop signal")

    def _new_rows(self) -> list[dict]:
        try:
            with open(self.record, "rb") as f:
                f.seek(self._offset)
                data = f.read()
        except OSError:
            return []
        self._offset += len(data)
        lines = (self._partial + data).split(b"\n")
        self._partial = lines.pop()
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def _from_record(self) -> str | None:
        for row in self._new_rows():
            ref = create_refusal(row)
            if ref is None:
                if row.get("episode_failed") is None or row.get("env"):
                    self.refused = 0            # a desktop was made: the streak is over
                continue
            status, code = ref
            self.refused += 1
            what = f"HTTP {status}{' ' + code if code else ''}"
            if code in STOP_CODES or status == 402:
                return f"Drums refused a desktop for this run ({what}): {str(row.get('error') or '')[:300]}"
            if self.refused >= self.limit:
                self.status = "failed"
                return (f"{self.refused} desktop creates in a row were refused (last: {what}: "
                        f"{str(row.get('error') or '')[:300]}); stopping instead of retrying")
        return None

    def check(self) -> str | None:
        return self._from_file() or self._from_record() or (self.rep.ended if self.rep else None) or self._from_console()

    def preflight(self) -> str | None:
        """Before an attempt starts (a Modal retry, a resume): a console run that has ended."""
        return self._from_console(force=True)

    # -- the loop --

    def _fire(self, reason: str) -> None:
        self.reason = reason
        log_error(f"stopping the run: {reason}")
        busy = checkpoint_in_progress(self.run_dir)
        if busy is not None and self.grace_s > 0:
            print(f"[drums_rl] waiting up to {self.grace_s:.0f} s for {busy.name} to finish saving", flush=True)
            t0 = time.monotonic()
            while not complete(busy) and time.monotonic() - t0 < self.grace_s and not self._stop.is_set():
                time.sleep(min(2.0, self.every_s))
            print(f"[drums_rl] {busy.name} {'saved' if complete(busy) else 'not complete; it is moved aside on a resume'}", flush=True)
        self._fired.set()
        if self.on_stop:
            self.on_stop()

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                reason = self.check()
            except Exception as e:  # noqa: BLE001 - the watch must never take the run down
                print(f"[drums_rl] stop watch: {type(e).__name__}: {e}"[:300], flush=True)
                continue
            if reason:
                self._fire(reason)
                return

    def __enter__(self):
        """Arms the watch: a stop file of an earlier attempt is removed, old record rows are skipped, and the env
        workers (child processes started after this) learn the stop file from DRUMS_STOP_FILE."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.stop_file.unlink(missing_ok=True)
        try:
            self._offset = self.record.stat().st_size
        except OSError:
            self._offset = 0
        os.environ["DRUMS_STOP_FILE"] = str(self.stop_file)
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if os.environ.get("DRUMS_STOP_FILE") == str(self.stop_file):
            os.environ.pop("DRUMS_STOP_FILE", None)
        return False


def cmd_train(cfg: dict, a) -> int:
    run_dir = runs_dir() / cfg["run"]["name"]
    if cfg["run"]["method"] == "sft":
        # supervised: no desktops and no rollouts; the rows are on the runs volume ([sft] data, from drums_sft.py)
        data = Path(sft_values(cfg)["DATA_DIR"])
        if not any(data.glob("*.jsonl")):
            raise SystemExit(f"[sft] data = {data}: no rows there (write them with drums_sft.py)")
        p = write_toml(render_sft(cfg), runs_dir() / "configs" / "train.toml")
        entry = "sft"
    else:
        ids, tdir = tasks("train")
        p = write_toml(render_train(cfg, ids, tdir), runs_dir() / "configs" / "train.toml")
        check_harness(p.read_text())
        entry = "rl"
    with Reporter(cfg, run_dir, run_dir / "drums-record.jsonl") as rep:
        rc = _train(cfg, a, run_dir, p, rep) if entry == "rl" else _train(cfg, a, run_dir, p, rep, entry)
        stopped = run_dir / "STOPPED"
        info = json.loads(stopped.read_text()) if stopped.exists() else {}
        rep.close(info.get("status") or "completed", info.get("reason") or "the train command finished")
    return rc


def write_stopped(run_dir: Path, reason: str, status: str | None = None) -> None:
    last = latest_complete(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "STOPPED").write_text(json.dumps({"reason": reason, "last": str(last), "t": time.time(),
                                                 **({"status": status} if status else {})}) + "\n")


LOADER_SHARING_STRATEGIES = ("", "file_system")
LOADER_HOOK = Path(__file__).resolve().parent / "loader_hook"


def loader_env(cfg: dict, entry: str) -> dict[str, str]:
    """Environment for prime-rl's process: empty unless this is a supervised run with [sft] loader_sharing_strategy
    set. Then common/loader_hook (a sitecustomize) sets torch's tensor sharing strategy for the DataLoader worker and
    the trainer, and OMP_NUM_THREADS=1 keeps the forked worker's OpenMP pool to one thread. Reinforcement learning runs
    never get any of it."""
    strategy = str(cfg["sft"].get("loader_sharing_strategy") or "")
    if entry != "sft" or not strategy:
        return {}
    path = os.pathsep.join([str(LOADER_HOOK), *([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])])
    return {"DRUMS_LOADER_SHARING_STRATEGY": strategy, "OMP_NUM_THREADS": "1", "PYTHONPATH": path}


def init_args(cfg: dict) -> list[str]:
    """prime-rl's arguments for [run] init_from: none without it. Checked before any GPU work so a missing or partial
    checkpoint fails at once. A resume still passes it: prime-rl loads the run's own checkpoint first when there is one."""
    init = cfg["run"].get("init_from")
    if not init:
        return []
    step = Path(init)
    if not complete(step):
        raise SystemExit(f"[run] init_from: {step} is not a complete checkpoint with trainer weights")
    print(f"[drums_rl] starting from the weights of {step}", flush=True)
    return ["--trainer.model.init-from", str(step)]


def _train(cfg: dict, a, run_dir: Path, p: Path, rep: Reporter | None = None, entry: str = "rl") -> int:
    probe = Meter(cfg, "train", *gpu_kind(cfg))
    reason = probe.over()
    if reason:
        print(f"[drums_rl] {reason}: not starting (raise [budget] to continue)", flush=True)
        return 0
    watch = StopWatch(cfg, run_dir, run_dir / "drums-record.jsonl", rep, every_s=float(cfg["run"].get("stop_watch_s", 5)),
                      console_every_s=float(cfg["run"].get("console_poll_s", 30)))
    ended = watch.preflight() or (rep.ended if rep else None)
    if ended:
        log_error(f"not starting: {ended}")
        write_stopped(run_dir, ended, "cancelled")
        return 0
    (run_dir / "STOPPED").unlink(missing_ok=True)     # a stop of an earlier attempt is not this attempt's reason
    desktops = run_dir / DESKTOPS_FILE
    release_desktops(desktops, "left by an earlier attempt")
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ["DRUMS_DESKTOPS_FILE"] = str(desktops)
    hook = loader_env(cfg, entry)
    if hook:
        print(f"[drums_rl] SFT data loader: {hook['DRUMS_LOADER_SHARING_STRATEGY']} tensor sharing, OMP_NUM_THREADS=1",
              flush=True)
        os.environ.update(hook)
    args = init_args(cfg)
    if run_dir.is_dir() and any(run_dir.iterdir()):
        moved = move_partial_steps(run_dir)
        if moved:
            print(f"[drums_rl] moved incomplete checkpoints aside: {moved} -> {run_dir / 'checkpoints-partial'}", flush=True)
        last = latest_complete(run_dir)
        print(f"[drums_rl] resuming {run_dir} from {last.name if last else 'scratch (no complete checkpoint)'}", flush=True)
        args.append("--resume")
    def on_signal(signum, _frame):
        raise Interrupted(signum)
    handlers = {}
    if threading.current_thread() is threading.main_thread():
        handlers = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with Meter(cfg, "train", *gpu_kind(cfg), limits=True) as m, watch:
            rc = run_stoppable(UV_RUN + [entry, "@", str(p), *args, *a.extra], m, watch)
    except Interrupted as e:
        for s in handlers:
            signal.signal(s, signal.SIG_IGN)    # a second signal must not cut the release short
        name = signal.Signals(e.signum).name
        release_desktops(desktops, f"{name}")
        log_error(f"{name}: prime-rl stopped and its desktops closed. The trainer run stays open, so a retry of this "
                  f"attempt (a preemption) goes on from the last complete checkpoint: {latest_complete(run_dir)}")
        raise SystemExit(128 + e.signum)
    finally:
        for s, h in handlers.items():
            signal.signal(s, h)
    release_desktops(desktops, "prime-rl ended")
    if watch.reason:
        last = latest_complete(run_dir)
        log_error(f"stopped: {watch.reason}. Last complete checkpoint: {last}. The GPUs are released; this is not retried.")
        write_stopped(run_dir, watch.reason, watch.status)
        return 0                              # the run has ended outside: retrying would only burn GPU time
    if m.reason:
        last = latest_complete(run_dir)
        print(f"[drums_rl] stopped: {m.reason}. Last complete checkpoint: {last}", flush=True)
        write_stopped(run_dir, m.reason)
        return 0                              # a budget stop is the end of the run, not a failure to retry
    if rc != 0:
        raise SystemExit(f"{entry} exited {rc}; logs under {run_dir}/logs (a retry resumes from the last complete checkpoint)")
    return 0


def wait_for_server(url: str, proc: subprocess.Popen, timeout_s: int = 1800) -> None:
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise SystemExit(f"inference server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    print(f"[drums_rl] inference up after {time.time() - t0:.0f} s", flush=True)
                    return
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(10)
    raise SystemExit(f"inference server not ready after {timeout_s} s")


def complete_export(model_dir: Path, snapshot: Path) -> None:
    """An export holds config + safetensors; vLLM also needs the tokenizer, chat template and image processor config."""
    for f in snapshot.iterdir():
        if f.name.endswith((".safetensors", ".index.json")) or f.name == "config.json":
            continue
        if not (model_dir / f.name).exists():
            shutil.copy(os.path.realpath(f), model_dir / f.name)


def cmd_evaluate(cfg: dict, a) -> dict:
    model = a.model if a.model != "base" else cfg["model"]["repo"]
    if model != cfg["model"]["repo"]:
        if not Path(model).is_dir():
            raise SystemExit(f"{model} is not a directory (pass `base` or an export from `export`)")
        complete_export(Path(model), snapshot_dir(cfg))
    ids, tdir = tasks(a.split)
    inf, ev = render_eval(cfg, model, ids, tdir, a.k, a.tag, a.inflight)
    out = runs_dir() / "eval" / a.tag
    ip, ep = write_toml(inf, out / "inference.toml"), write_toml(ev, out / "eval.toml")
    check_harness(ev)
    with side_command_label(cfg), Meter(cfg, f"eval:{a.tag}", 16, 64):
        server = subprocess.Popen(UV_RUN + ["inference", "@", str(ip)], cwd=PRIME_RL, env=child_env())
        try:
            wait_for_server("http://127.0.0.1:8000/v1/models", server)
            args = UV_RUN + ["eval", "@", str(ep)] + (["--resume"] if (out / a.tag).is_dir() else [])
            rc = sh(args, check=False)
        finally:
            server.terminate()
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                server.kill()
    report = pool_report(read_records(out / f"{a.tag}.jsonl"), a.k)
    report.update(tag=a.tag, model=model, split=a.split, k=a.k, eval_exit_code=rc)
    (out / "result.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_task"}, indent=1), flush=True)
    return report


def cmd_scan(cfg: dict, a) -> dict:
    a.model, a.split, a.k, a.tag = "base", "train", 2, a.tag or "scan-step0"
    return cmd_evaluate(cfg, a)


def cmd_export(cfg: dict, a) -> Path:
    run_dir = runs_dir() / cfg["run"]["name"]
    step = run_dir / "checkpoints" / f"step_{a.step}" if a.step is not None else latest_complete(run_dir)
    if step is None or not complete(step):
        raise SystemExit(f"no complete checkpoint {'step_' + str(a.step) if a.step is not None else ''} under {run_dir}")
    # outside the checkpoint dir: keep_last rotates old step dirs away, an export inside one would go with it
    out = runs_dir() / "exports" / cfg["run"]["name"] / step.name
    out.parent.mkdir(parents=True, exist_ok=True)
    if cfg["run"].get("adapter") == "lora":
        # <out>/adapter: the PEFT adapter (adapter_model.safetensors + adapter_config.json), small, what a member
        # downloads by default. <out>: the adapter merged into the base, a full model like any export, so the pick
        # evaluation, serve.py and the merged download read it unchanged (it costs the base model's size again).
        lo, adapter = cfg["lora"], out / "adapter"
        sh(UV_RUN + ["python", str(HERE / "drums_lora_export.py"), str(step), str(adapter), "--rank", str(lo["rank"]),
                     "--alpha", str(lo["alpha"]), "--base", cfg["model"]["repo"]])
        sh(UV_RUN + ["python", str(HERE / "drums_lora_merge.py"), str(snapshot_dir(cfg)), str(adapter), str(out)])
        complete_export(out, snapshot_dir(cfg))
        print(f"[drums_rl] exported the LoRA adapter of {step} -> {adapter} and the merged model -> {out}", flush=True)
        return out
    sh(UV_RUN + ["python", "tools/convert_dcp_to_bf16.py", str(step), str(out), "--workers", "2", "--overwrite"])
    complete_export(out, snapshot_dir(cfg))
    print(f"[drums_rl] exported {step} -> {out}", flush=True)
    return out


def cmd_spend(cfg: dict, a) -> None:
    path = runs_dir() / "spend.jsonl"
    rows = read_ledger(path)
    for r in rows.values():
        h = max(0.0, r["t"] - r["t0"]) / 3600
        print(f"{r['what']:24s} {r['gpus']} x {r['gpu']:28s} {h:7.2f} h  {h * r['usd_per_h']:9.2f} USD")
    usd, hours = spent(path)
    print(f"{'total':24s} {'':32s} {hours:7.2f} h  {usd:9.2f} USD   (budget {cfg['budget'].get('usd') or 'off'})")


def cmd_render(cfg: dict, a) -> None:
    out = Path(a.out)
    split_dir = Path(a.tasks) if a.tasks else runs_dir() / "tasks" / "train"
    ids = explode_tasks(split_dir, out / "train-json")
    write_toml(render_train(cfg, ids, out / "train-json"), out / "train.toml")
    write_toml(render_train(cfg, ids, out / "train-json", smoke=True), out / "smoke.toml")
    inf, ev = render_eval(cfg, cfg["model"]["repo"], ids, out / "train-json", 2, "scan-step0", 48)
    write_toml(inf, out / "eval-inference.toml")
    write_toml(ev, out / "eval.toml")
    print(f"rendered {len(ids)} tasks into {out}/{{train,smoke,eval-inference,eval}}.toml")


# --- the pool report --------------------------------------------------------------------------------------------------

def read_records(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def pool_report(rows: list[dict], group_size: int, last: int = 0) -> dict:
    """Per task: scored episodes and success rate (valid episodes only). Pool numbers: mixed tasks (0 < rate < 1), pooled
    rate, and the expected share of GRPO groups with zero advantage, sum over tasks of p^G + (1 - p)^G, averaged: those
    groups give no gradient and prime-rl discards them. D1: 64 variants, the share went from few at step 1 to 93% at step
    5, and one optimizer step then needed up to 7,872 episodes."""
    rows = [r for r in rows if r.get("task")]
    if last:
        rows = rows[-last:]
    per: dict = {}
    for r in rows:
        v = per.setdefault(r["task"], {"task": r["task"], "episodes": 0, "scored": 0, "successes": 0, "invalid": 0,
                                        "errored": 0})
        v["episodes"] += 1
        if r.get("ok") is False or r.get("episode_failed"):
            v["errored"] += 1
        elif r.get("valid") is False or r.get("dropped"):
            v["invalid"] += 1
        elif r.get("reward") is not None:
            v["scored"] += 1
            v["successes"] += int(float(r["reward"]) >= 1.0)
    rates = []
    for v in per.values():
        v["rate"] = v["successes"] / v["scored"] if v["scored"] else None
        if v["rate"] is not None:
            rates.append(v["rate"])
    g = int(group_size)
    zero = [p ** g + (1 - p) ** g for p in rates]
    scored = sum(v["scored"] for v in per.values())
    return {"tasks": len(per), "episodes": len(rows), "scored": scored,
            "pooled_rate": (sum(v["successes"] for v in per.values()) / scored) if scored else None,
            "mixed": sum(1 for p in rates if 0 < p < 1), "floor": sum(1 for p in rates if p == 0),
            "ceiling": sum(1 for p in rates if p == 1), "group_size": g,
            "expected_zero_advantage_share": round(sum(zero) / len(zero), 3) if zero else None,
            "per_task": sorted(per.values(), key=lambda v: v["task"])}


def cmd_pool_report(cfg: dict | None, a) -> dict:
    rep = pool_report(read_records(Path(a.records)), a.group_size, a.last)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_task"}, indent=1))
    return rep


# --- entry ------------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "check", "smoke", "spend"):
        sp.add_parser(name)
    t = sp.add_parser("train")
    t.add_argument("extra", nargs=argparse.REMAINDER, help="extra prime-rl arguments, after --")
    s = sp.add_parser("scan")
    s.add_argument("--tag", default="")
    s.add_argument("--inflight", type=int, default=48)
    e = sp.add_parser("evaluate")
    e.add_argument("--model", default="base", help="`base` or an export directory")
    e.add_argument("--split", choices=("train", "heldout"), default="heldout")
    e.add_argument("--k", type=int, default=6)
    e.add_argument("--tag", required=True)
    e.add_argument("--inflight", type=int, default=48)
    x = sp.add_parser("export")
    x.add_argument("--step", type=int, default=None, help="default: the latest complete checkpoint")
    r = sp.add_parser("render")
    r.add_argument("--out", required=True)
    r.add_argument("--tasks", default="", help="a directory with tasks.jsonl (default: the runs volume's tasks/train)")
    p = sp.add_parser("pool-report")
    p.add_argument("records")
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--last", type=int, default=0, help="only the last N rows (a training record: the recent policy)")
    a = ap.parse_args(argv)
    if a.cmd == "pool-report":
        cmd_pool_report(None, a)
        return 0
    if getattr(a, "extra", None) and a.extra[:1] == ["--"]:
        a.extra = a.extra[1:]
    cfg = load_config(a.config)
    fn = {"download": cmd_download, "check": cmd_check, "smoke": cmd_smoke, "train": cmd_train, "scan": cmd_scan,
          "evaluate": cmd_evaluate, "export": cmd_export, "spend": cmd_spend, "render": cmd_render}[a.cmd]
    rc = fn(cfg, a)
    return rc if isinstance(rc, int) else 0


if __name__ == "__main__":
    sys.exit(main())
