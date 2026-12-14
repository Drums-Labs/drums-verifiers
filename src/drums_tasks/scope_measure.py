"""Measure each family's side effects for the reward audit's expect_only scope, on a live drumsd host.

    python3 -m drums_tasks.scope_measure --tasks DIR --out OUT [--per-family 3] [--repeats 2] [--workers 8] [--only F,...]

A task in expect_only mode (drumsd >= the release with Drums-Labs/drumsd#57 and #58) lists every file under the home
folder that changed since the end of its setup and that its `expected` globs do not cover. Built tasks name in
`expected` exactly what the task may change (the family's `allow`); what else the desktop's apps rewrite on their own
(file manager tags, recent files, settings caches) must be measured, never guessed. Per task:
  1. create an env with the task, its scope switched to {"mode": "expect_only", "expected": [], "roots": ["~"]}, so the
     audit lists every change (setup records the start state);
  2. fork it into `repeats` children that do nothing and `repeats` children that run the scripted oracle;
  3. verify each and keep the audit's changed, created and deleted paths.
Per family (OUT/scope_sets.json):
  ignore       every path a do-nothing child changed (the apps' own churn), plus every path the oracle changed outside
               the task's `allow` in at least two of the family's tasks (churn the solution's actions cause, the same
               path in different tasks); home-relative (`~/...`)
  unexplained  paths the oracle changed outside `allow` in one task only: not ignored, listed for a person to read
  truncated    true when a child changed more paths of one kind than the audit lists (50): the set is incomplete and the
               family must not be built in expect_only mode until it is measured on fewer changes
Writes OUT/records.jsonl (resumable) and OUT/scope_sets.json. Connection and token as drums_tasks.validate.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import datetime
import fnmatch
import json
import os
import random
import sys
import threading
import time

import drums

from .core import HOME
from .validate import load, resolve_token, retry_overloaded, run_actions

LOCK = threading.Lock()
LISTED = 50   # the audit lists at most this many paths of each kind
KINDS = ("changed", "created", "deleted")


def measuring(task: dict) -> dict:
    """The task with its scope switched to list every change under the home folder."""
    t = copy.deepcopy(task)
    t["evaluator"]["scope"] = {"mode": "expect_only", "expected": [], "roots": ["~"]}
    t.pop("drums_rules", None)          # a rule would turn a listed change into a failed attempt; only the list is read
    return t


def home_rel(path: str) -> str:
    return "~" + path[len(HOME):] if path == HOME or path.startswith(HOME + "/") else path


def child(name: str, env, actions) -> dict:
    fails = run_actions(env, actions)
    try:
        r = retry_overloaded(lambda: env.verify(strict=False))
        sc = (r.audit or {}).get("scope") or {}
        out = {"name": name, "valid": r.valid, "ran": sc.get("ran"), "mode": sc.get("mode"), "diff": sc.get("diff"),
               "flags": (r.audit or {}).get("flags"), **{k: list(sc.get(k) or []) for k in KINDS}}
    except drums.DrumsError as e:
        out = {"name": name, "valid": False, "error": f"{type(e).__name__}: {e}"[:300]}
    out["step_failures"] = fails
    return out


def run_task(c, task: dict, sol: dict, repeats: int) -> dict:
    rec = {"id": task["id"], "family": sol["family"], "allow": task["evaluator"]["scope"].get("allow") or []}
    parent, kids = None, []
    try:
        try:
            parent = retry_overloaded(lambda: c.create(task=measuring(task), idle_timeout=900))
            parent.wait_valid(timeout=120)
        except drums.DrumsError as e:
            rec["setup_error"] = f"{type(e).__name__}: {e}"[:400]
            return rec
        cands = [(f"noop{i}", []) for i in range(repeats)] + [(f"oracle{i}", sol["oracle"]) for i in range(repeats)]
        fr = retry_overloaded(lambda: parent.fork(len(cands), strict=False, keep_state=False, idle_timeout=900))
        kids = list(fr)
        if len(kids) != len(cands):
            rec["setup_error"] = f"fork made {len(kids)} of {len(cands)} children"
            return rec
        with cf.ThreadPoolExecutor(len(cands)) as ex:
            rec["children"] = list(ex.map(lambda nk: child(nk[0][0], nk[1], nk[0][1]), zip(cands, kids)))
    except Exception as e:  # noqa: BLE001 - a harness error is recorded, not raised
        rec["setup_error"] = f"harness: {type(e).__name__}: {e}"[:400]
    finally:
        for k in kids + ([parent] if parent is not None else []):
            try:
                k.close()
            except Exception:  # noqa: BLE001
                pass
    return rec


def covered(path: str, globs) -> bool:
    return any(fnmatch.fnmatch(path, g) for g in globs)


def aggregate(records: list) -> dict:
    """The measured sets per family (pure: from the records)."""
    fams = {}
    for r in records:
        f = fams.setdefault(r["family"], {"tasks": 0, "children": 0, "unusable": 0, "noop": set(), "oracle": {},
                                          "truncated": False})
        f["tasks"] += 1
        kids = r.get("children") or []
        good = [k for k in kids if k.get("ran") and k.get("mode") == "expect_only" and not k.get("error")]
        f["unusable"] += (len(kids) - len(good)) + (1 if r.get("setup_error") else 0)
        f["children"] += len(good)
        for k in good:
            paths = {p for kind in KINDS for p in k[kind]}
            if any(len(k[kind]) >= LISTED or (k.get("diff") or {}).get(kind, 0) > len(k[kind]) for kind in KINDS):
                f["truncated"] = True
            if k["name"].startswith("noop"):
                f["noop"] |= paths
            else:
                for p in paths:
                    if not covered(p, r["allow"]):
                        f["oracle"].setdefault(p, set()).add(r["id"])
    out = {}
    for fam, f in sorted(fams.items()):
        noop = {home_rel(p) for p in f["noop"]}
        repeated = {home_rel(p) for p, ids in f["oracle"].items() if len(ids) >= 2}
        once = {home_rel(p) for p, ids in f["oracle"].items() if len(ids) < 2} - noop
        out[fam] = {"ignore": sorted(noop | repeated), "unexplained": sorted(once), "truncated": f["truncated"],
                    "tasks": f["tasks"], "children": f["children"], "unusable": f["unusable"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=3, help="tasks per family (seeded sample)")
    ap.add_argument("--repeats", type=int, default=2, help="do-nothing and oracle children per task, each")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--sample-seed", type=int, default=20261214)
    ap.add_argument("--url", default=None)
    ap.add_argument("--token-file", default=None)
    a = ap.parse_args(argv)
    tasks, sols = load(a.tasks)
    only = set(a.only.split(",")) if a.only else None
    by_fam = {}
    for t in tasks:
        by_fam.setdefault(sols[t["id"]]["family"], []).append(t)
    rnd = random.Random(a.sample_seed)
    pick = [t for fam in sorted(by_fam) if not only or fam in only
            for t in sorted(rnd.sample(by_fam[fam], min(a.per_family, len(by_fam[fam]))), key=lambda t: t["id"])]
    os.makedirs(a.out, exist_ok=True)
    rp = os.path.join(a.out, "records.jsonl")
    done = {json.loads(x)["id"] for x in open(rp)} if os.path.exists(rp) else set()
    todo = [t for t in pick if t["id"] not in done]
    print(f"{len(pick)} tasks picked, {len(done)} done, {len(todo)} to run, {a.workers} workers", flush=True)
    c = drums.connect(a.url, resolve_token(a.token_file))
    t0, n = time.time(), [0]

    def one(t):
        rec = run_task(c, t, sols[t["id"]], a.repeats)
        with LOCK:
            with open(rp, "a") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
            n[0] += 1
            print(f"[{time.time() - t0:6.0f}s] {n[0]}/{len(todo)} {rec['id']} {rec.get('setup_error') or 'ok'}", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    keep = {t["id"] for t in pick}
    sets = aggregate([json.loads(x) for x in open(rp) if json.loads(x)["id"] in keep])
    doc = {"measured_at": datetime.date.today().isoformat(), "per_family": a.per_family, "repeats": a.repeats,
           "tasks_index": json.load(open(os.path.join(a.tasks, "index.json"))).get("sha256"), "families": sets}
    with open(os.path.join(a.out, "scope_sets.json"), "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({fam: {k: (len(v) if isinstance(v, list) else v) for k, v in s.items()} for fam, s in sets.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
