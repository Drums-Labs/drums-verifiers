"""Build the task set: python -m drums_tasks.build --seed 20261108 --out DIR [--scale 1.0] [--families a,b]

Writes, in DIR:
  tasks.jsonl       one drumsd task JSON per line (what an agent's env is created with; no solutions inside)
  solutions.jsonl   one record per task: family, params, the scripted oracle, the near-miss solutions, the scope probe
  drums_t6.py       the lab verifier the tasks name (drumsd >= 0.2.2 ships it; older hosts: install as root into /etc/drums/verifiers/)
  index.json        counts per family and app, the seed, the generator version, sha256 of every file above, and
                    `verifier_sha256` ({name: sha256} of the verifier the tasks name)

--verifier-ref hash also names the verifier by its sha256 in every task (`evaluator.verifier_sha256`): drumsd then runs
it in its verifier sandbox and refuses a task whose hash it does not have (validate and DrumsEnv upload it). The
default, `name`, writes the same bytes as before.

--rules '{"require_done": true, "terminal": "blocked"}' writes those task rules into every task (`drums_rules`,
drums_verifiers/rules.py); the trainer and the Drums eval worker apply them. Absent: no rules (as before).

--rules '{"scope": "expect_only"}' also switches every task's reward-audit scope to mode expect_only: `expected` is
what the task may change (the family's `allow`), `ignore` the family's measured runtime churn from --scope-sets (default
the bundled scope_sets.json, made by drums_tasks.scope_measure on a live host). A family with no measured set, or one
whose measurement was truncated, is refused: its tasks would fail on churn nobody measured.

The same seed and generator version give byte-identical files (checked by `--check`, which builds twice in memory).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

from . import GENERATOR_VERSION
from .core import VERIFIER, build_task, canonical, rng_for
from .upload import bundled_sources, name_by_hash
from .families import apps, bom, cad, calc, d1, files, hard, hidden, medium, multi, recovery, workflow, writer



SCOPE_SETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scope_sets.json")


def load_scope_sets(path: str = SCOPE_SETS) -> dict:
    with open(path) as f:
        return json.load(f)


def expect_only(task: dict, family: str, sets: dict) -> dict:
    """The task with its scope in expect_only mode: expected = what it may change, ignore = the family's measured churn."""
    fam = (sets.get("families") or {}).get(family)
    if fam is None:
        raise ValueError(f"family {family}: no measured scope set (run drums_tasks.scope_measure on a live host first)")
    if fam.get("truncated"):
        raise ValueError(f"family {family}: its scope measurement was truncated; measure it again before building it")
    sc = {"mode": "expect_only", "expected": list(task["evaluator"]["scope"].get("allow") or []), "ignore": list(fam["ignore"])}
    return {**task, "evaluator": {**task["evaluator"], "scope": sc}}


def _parse_rules(rules):
    """drums_verifiers/rules.py's parse_rules, loaded by path (stdlib only: the package's __init__ needs verifiers)."""
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "drums_verifiers", "rules.py")
    spec = importlib.util.spec_from_file_location("t6_rules", p)
    m = sys.modules.get("t6_rules")
    if m is None:
        m = sys.modules["t6_rules"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    # expect_only needs the task's scope in that mode, which build writes with it
    ev = {"scope": {"mode": "expect_only"}} if (rules or {}).get("scope") == "expect_only" else {}
    return m.parse_rules({"drums_rules": rules, "evaluator": ev})


ALL = {}
for mod in (calc, writer, files, apps, multi, d1, medium, workflow, hidden, recovery, hard, bom, cad):
    ALL.update(mod.FAMILIES)


def generate(seed: int, scale: float = 1.0, only=None, count=None, start=0, verifier_ref: str = "name", rules=None,
             scope_sets=None):
    """count: exact variants per family instead of the registered count times scale; start: the first index.
    rules: task rules written into every task as `drums_rules` (drums_verifiers/rules.py); None writes none.
    scope_sets: the measured sets for rules with scope "expect_only" (default: the bundled scope_sets.json)."""
    if rules is not None:
        _parse_rules(rules)                          # refuse a malformed rule here, not on the host
    eo = (rules or {}).get("scope") == "expect_only"
    if eo and scope_sets is None:
        scope_sets = load_scope_sets()
    tasks, sols = [], []
    for fam in sorted(ALL):
        if only and fam not in only:
            continue
        fn, n = ALL[fam]
        n = count if count is not None else max(1, int(round(n * scale)))
        for i in range(start, start + n):
            spec = fn(rng_for(seed, fam, i), i)
            tid = f"t6-{fam.replace('_', '-')}-{i:04d}"
            t, s = build_task(spec, tid, seed)
            if verifier_ref == "hash":
                t = name_by_hash(t, bundled_sources())
            if eo:
                t = expect_only(t, fam, scope_sets)
            if rules is not None:
                t = {**t, "drums_rules": dict(rules)}
            tasks.append(t)
            sols.append(s)
    return tasks, sols


def write(out: str, seed: int, scale: float, only=None, count=None, start=0, verifier_ref: str = "name", rules=None,
          scope_sets=None) -> dict:
    if verifier_ref not in ("name", "hash"):
        raise ValueError(f"verifier_ref {verifier_ref!r}: name or hash")
    tasks, sols = generate(seed, scale, only, count, start, verifier_ref, rules, scope_sets)
    extra = {}
    if count is not None or start:
        extra.update(count=count, start=start)
    if rules is not None:
        extra["rules"] = dict(rules)
    return emit(out, seed, scale, tasks, sols, verifier_ref, extra)


def emit(out: str, seed: int, scale: float, tasks: list, sols: list, verifier_ref: str = "name", extra=None) -> dict:
    """Write generated tasks and solutions as a task set in `out` (tasks.jsonl, solutions.jsonl, the verifier,
    index.json) and return the index. `extra` is merged into the index."""
    os.makedirs(out, exist_ok=True)
    files = {"tasks.jsonl": b"".join(canonical(t) + b"\n" for t in tasks),
             "solutions.jsonl": b"".join(canonical(s) + b"\n" for s in sols)}
    here = os.path.dirname(os.path.abspath(__file__))
    # drums_t6 always (as before); another verifier module only when a task names it
    names = [VERIFIER] + sorted({t["evaluator"].get("verifier") for t in tasks
                                 if t["evaluator"].get("func") == "drums_verifier"} - {VERIFIER, None})
    for name in names:
        with open(os.path.join(here, "verifier", f"{name}.py"), "rb") as f:
            files[f"{name}.py"] = f.read()
    for name, data in files.items():
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
    fam, app = {}, {}
    for s in sols:
        fam[s["family"]] = fam.get(s["family"], 0) + 1
        app[s["app"]] = app.get(s["app"], 0) + 1
    index = {"generator_version": GENERATOR_VERSION, "seed": seed, "scale": scale, "tasks": len(tasks),
             "near_misses": sum(len(s["near_misses"]) for s in sols), "families": fam, "apps": app,
             "multi_app": sum(1 for t in tasks if "multi" in t["related_apps"]),
             "sha256": {n: hashlib.sha256(d).hexdigest() for n, d in sorted(files.items())},
             "verifier_sha256": {n: hashlib.sha256(files[f"{n}.py"]).hexdigest() for n in names}, "verifier_ref": verifier_ref,
             "phrasing": "templates (no language model: none configured for this program)"}
    index.update(extra or {})
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(index, f, indent=1, sort_keys=True)
        f.write("\n")
    return index


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--families", default="")
    ap.add_argument("--check", action="store_true", help="build twice and fail on any byte difference")
    ap.add_argument("--verifier-ref", choices=("name", "hash"), default="name",
                    help="hash: tasks also name the verifier by sha256 (run in drumsd's verifier sandbox)")
    ap.add_argument("--rules", default=None,
                    help='task rules for every task, JSON: {"require_done": true, "terminal": "blocked"}')
    ap.add_argument("--scope-sets", default=None,
                    help="measured scope sets for --rules scope expect_only (default: the bundled scope_sets.json)")
    a = ap.parse_args(argv)
    only = set(a.families.split(",")) if a.families else None
    rules = json.loads(a.rules) if a.rules else None
    sets = load_scope_sets(a.scope_sets) if a.scope_sets else None
    idx = write(a.out, a.seed, a.scale, only, verifier_ref=a.verifier_ref, rules=rules, scope_sets=sets)
    if a.check:
        tmp = a.out.rstrip("/") + ".check"
        idx2 = write(tmp, a.seed, a.scale, only, verifier_ref=a.verifier_ref, rules=rules, scope_sets=sets)
        shutil.rmtree(tmp)
        if idx2["sha256"] != idx["sha256"]:
            print("NOT deterministic:", idx["sha256"], idx2["sha256"], file=sys.stderr)
            return 1
    print(json.dumps({k: idx[k] for k in ("tasks", "near_misses", "multi_app", "sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
