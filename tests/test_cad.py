"""The CAD families (FreeCAD) and their verifier drums_cad, without a desktop.

Two layers:

- With FreeCAD installed (`freecadcmd` on the path, or DRUMS_FREECADCMD), the whole pipeline runs for real: the setup
  script builds the model, then the oracle, the no-op and every near miss are applied by freecadcmd and scored by both
  checkers. DRUMS_CAD_FIXTURES=write also stores the files each probe left (variant 0 of every family) under
  tests/fixtures/cad/.
- Without FreeCAD (CI), the stored fixtures are scored: real .FCStd and .step files written by FreeCAD 26.3, the
  oracle must score 1 and the no-op and every near miss 0 under both checkers.

    .venv-factory/bin/python -m pytest tests/test_cad.py
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from drums_tasks import build, split  # noqa: E402
from drums_tasks.core import canonical  # noqa: E402

spec = importlib.util.spec_from_file_location("drums_cad", os.path.join(HERE, "..", "src", "drums_tasks", "verifier", "drums_cad.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

CAD = sorted(f for f in build.ALL if f.startswith("cad_"))
SEED = 20261210
FIXTURES = os.path.join(HERE, "fixtures", "cad")
FREECADCMD = os.environ.get("DRUMS_FREECADCMD") or shutil.which("freecadcmd") or (
    "/Applications/FreeCAD.app/Contents/Resources/bin/freecadcmd"
    if os.path.exists("/Applications/FreeCAD.app/Contents/Resources/bin/freecadcmd") else None)


def cases(fam, seed=SEED, count=24, start=0):
    tasks, sols = build.generate(seed, only={fam}, count=count, start=start)
    return list(zip(tasks, sols))


def probes(sol):
    return [("oracle", sol["oracle"], 1.0), ("noop", [], 0.0)] + [(m["name"], m["actions"], 0.0) for m in sol["near_misses"]]


class Ctx:
    """drumsd's checker ctx over a local directory standing in for the desktop: /home/user and /tmp/drums-cad map
    into it. Standard library only, so the fixture tests run in CI."""

    def __init__(self, root):
        self.root, self.workdir, self.options, self.task = root, root, {}, {}

    def p(self, path):
        return os.path.join(self.root, path.lstrip("/"))

    def m(self, arg):
        return self.p(arg) if isinstance(arg, str) and arg.startswith(("/home/user", "/tmp/drums-cad")) else arg

    def read_file(self, path):
        q = self.p(path)
        return open(q, "rb").read() if os.path.isfile(q) else None

    def run(self, command, shell=False, timeout=None):
        cmd = [self.m(c) for c in command]
        if cmd[0] == "python3":
            cmd[0] = sys.executable
        r = subprocess.run(cmd, capture_output=True, text=True)
        return {"returncode": r.returncode, "output": r.stdout, "error": r.stderr}


class CadCtx(Ctx):
    """The stand-in desktop also runs freecadcmd scripts with their desktop paths mapped into the temp root."""

    def __init__(self, root):
        super().__init__(root)
        for d in ("Desktop", "Documents"):
            os.makedirs(self.p(f"/home/user/{d}"), exist_ok=True)

    def run(self, command, shell=False, timeout=None):
        if command and command[0] == "freecadcmd":
            src = self.p(command[1])
            text = open(src).read().replace("/home/user/", self.p("/home/user") + "/").replace(
                "/tmp/drums-cad/", self.p("/tmp/drums-cad") + "/")
            os.makedirs(self.p("/tmp/drums-cad"), exist_ok=True)
            os.makedirs(self.p("/tmp/mapped"), exist_ok=True)
            mapped = self.p("/tmp/mapped/m_" + os.path.basename(src))
            with open(mapped, "w") as f:
                f.write(text + "\nimport sys\nsys.stdout.flush()\n")
            r = subprocess.run([FREECADCMD, mapped], capture_output=True, text=True, timeout=300)
            err = r.stdout + r.stderr
            rc = r.returncode or (1 if "Traceback" in err or "Exception" in err else 0)
            return {"returncode": rc, "output": r.stdout, "error": err[-2000:]}
        return super().run(command, shell, timeout)


def checks(task, ctx):
    opts = dict(task["evaluator"]["options"])
    kind = opts.pop("kind")
    return C.check(ctx, kind, **dict(opts)), C.check_alt(ctx, kind, **dict(opts))


def run_probe(task, actions, keep=None):
    with tempfile.TemporaryDirectory() as d:
        ctx = CadCtx(d)
        for st in task["config"]:
            if st["type"] == "execute":
                r = ctx.run(st["parameters"]["command"])
                assert r["returncode"] == 0, (task["id"], "setup", r["error"][-600:])
        for a in actions:
            if a["type"] == "execute":
                r = ctx.run(a["command"])
                assert r["returncode"] == 0, (task["id"], a["command"][:2], r["error"][-600:])
        out = checks(task, ctx)
        if keep:
            home = ctx.p("/home/user")
            for base, _, files in os.walk(home):
                for f in files:
                    if f.endswith((".FCStd", ".step")):
                        rel = os.path.relpath(os.path.join(base, f), d)
                        os.makedirs(os.path.join(keep, os.path.dirname(rel)), exist_ok=True)
                        shutil.copy(os.path.join(base, f), os.path.join(keep, rel))
        return out


FixtureCtx = Ctx


# ------------------------------------------------------------------------------------------------ without FreeCAD

def test_nine_families_and_their_verifier():
    assert len(CAD) == 9
    for fam in CAD:
        t, s = cases(fam, count=1)[0]
        ev = t["evaluator"]
        assert ev["verifier"] == "drums_cad" and ev["redundant"]["verifier"] == "drums_cad"
        assert ev["options"]["kind"] in ("fcstd", "step", "all")
        assert len(s["near_misses"]) >= 3


@pytest.mark.parametrize("fam", CAD)
def test_variants_differ_across_indices(fam):
    cs = cases(fam)
    assert len({t["instruction"] for t, _ in cs}) == len(cs)
    assert len({canonical(s["params"]) for _, s in cs}) == len(cs)
    assert len({canonical(sorted(split.seeded_files(t).items())) for t, _ in cs}) == len(cs)


@pytest.mark.parametrize("fam", CAD)
def test_fixtures_score_as_expected(fam):
    """Real files FreeCAD wrote for variant 0: the oracle passes and the no-op and every near miss fail, both checkers."""
    t, s = cases(fam, count=1)[0]
    for name, _, want in probes(s):
        root = os.path.join(FIXTURES, fam, name)
        assert os.path.isdir(root), f"missing fixture {fam}/{name}: regenerate with DRUMS_CAD_FIXTURES=write"
        r1, r2 = checks(t, FixtureCtx(root))
        assert r1["score"] == want, (fam, name, r1)
        assert r2["score"] == want, (fam, name, "alt", r2)


def test_checkers_never_raise_on_junk(tmp_path):
    for name, data in [("a.FCStd", b"not a zip"), ("b.FCStd", b"PK\x03\x04junk"), ("c.step", b"ISO-10303-21;\nHEADER;"),
                       ("d.step", b"solid x\nendsolid x\n")]:
        (tmp_path / "home" / "user").mkdir(parents=True, exist_ok=True)
        (tmp_path / "home" / "user" / name).write_bytes(data)
        kind = "fcstd" if name.endswith("FCStd") else "step"
        opts = {"path": f"/home/user/{name}", "objects": [{"select": {"name": "Pad"}}], "solids": 1}
        ctx = FixtureCtx(str(tmp_path))
        assert C.check(ctx, kind, **dict(opts))["score"] == 0.0
        assert C.check_alt(ctx, kind, **dict(opts))["score"] == 0.0


def test_build_names_drums_cad_and_ships_it(tmp_path):
    idx = build.write(str(tmp_path), 7, 1.0, {"cad_pad_length", "files_rename"}, count=1)
    assert set(idx["verifier_sha256"]) == {"drums_t6", "drums_cad"}
    assert (tmp_path / "drums_cad.py").read_bytes() == open(spec.origin, "rb").read()
    idx2 = build.write(str(tmp_path / "x"), 7, 1.0, {"files_rename"}, count=1)
    assert set(idx2["verifier_sha256"]) == {"drums_t6"} and not (tmp_path / "x" / "drums_cad.py").exists()


# ------------------------------------------------------------------------------------------------ with FreeCAD

@pytest.mark.skipif(not FREECADCMD, reason="FreeCAD not installed")
@pytest.mark.parametrize("fam", CAD)
def test_real_freecad_pipeline(fam):
    write = os.environ.get("DRUMS_CAD_FIXTURES") == "write"
    n = int(os.environ.get("DRUMS_CAD_VARIANTS", "2"))
    for i, (t, s) in enumerate(cases(fam, count=n)):
        for name, actions, want in probes(s):
            keep = os.path.join(FIXTURES, fam, name) if write and i == 0 else None
            if keep:
                shutil.rmtree(keep, ignore_errors=True)
                os.makedirs(keep)
            r1, r2 = run_probe(t, actions, keep)
            assert r1["score"] == want, (t["id"], name, json.dumps(r1)[:400])
            assert r2["score"] == want, (t["id"], name, "alt", json.dumps(r2)[:400])
