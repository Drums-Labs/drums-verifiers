"""The bill-of-materials families (Calc), without a desktop.

What runs here: variants differ across indices; the checker (primary and redundant) scores the oracle 1.0 and every
near miss and the no-op 0.0 on the files the solutions write; a sample goes through a real `soffice` when one is
installed (the oracle's file and the ODF near miss written by LibreOffice itself); a build of the families is
byte-identical twice. What still needs a live host: the GUI's own save path, the scope probe and the reward audit.

    .venv-factory/bin/python -m pytest tests/test_bom.py      (needs the generator pins: t6/requirements-factory.txt)
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
REQUIRE = os.environ.get("DRUMS_REQUIRE_FACTORY") == "1"   # the CI factory job: fail instead of skipping
if not REQUIRE:
    pytest.importorskip("openpyxl")
    pytest.importorskip("docx")

from test_d1 import SOFFICE, score  # noqa: E402

from drums_tasks import build, split  # noqa: E402
from drums_tasks.core import canonical  # noqa: E402

BOM = sorted(f for f in build.ALL if f.startswith("bom_"))
N = 24


def cases(fam, seed=20261210, count=N, start=0):
    tasks, sols = build.generate(seed, only={fam}, count=count, start=start)
    return list(zip(tasks, sols))


def test_ten_families():
    assert len(BOM) == 10
    for f in BOM:
        assert build.ALL[f][1] >= N


@pytest.mark.parametrize("fam", BOM)
def test_variants_differ_across_indices(fam):
    cs = cases(fam)
    assert len({t["instruction"] for t, _ in cs}) == N
    assert len({canonical(s["params"]) for _, s in cs}) == N
    assert len({canonical(sorted(split.seeded_files(t).items())) for t, _ in cs}) == N
    for t, s in cs:
        assert t["evaluator"]["verifier"] == "drums_t6"
        assert len(s["near_misses"]) >= 3, t["id"]
        assert len({m["name"] for m in s["near_misses"]}) == len(s["near_misses"])
        assert t["instruction"].endswith("Save the file in its current .xlsx format.")
        assert s["difficulty_hint"]["horizon"] in ("short", "medium")


@pytest.mark.parametrize("fam", BOM)
def test_oracle_passes_near_misses_and_noop_fail(fam):
    for t, s in cases(fam):
        probes = [("oracle", s["oracle"], 1.0), ("noop", [], 0.0)] + [(m["name"], m["actions"], 0.0) for m in s["near_misses"]]
        for name, actions, want in probes:
            r1, r2 = score(t, actions)
            assert r1["score"] == want, (t["id"], name, r1)
            assert r2["score"] == want, (t["id"], name, "alt", r2)


@pytest.mark.skipif(not SOFFICE, reason="soffice not installed")
@pytest.mark.parametrize("fam", BOM)
def test_through_libreoffice(fam):
    """The oracle and the near misses written by LibreOffice itself (the writer a GUI save goes through)."""
    for t, s in cases(fam, count=1):
        for name, actions, want in [("oracle", s["oracle"], 1.0)] + [(m["name"], m["actions"], 0.0) for m in s["near_misses"]]:
            r1, r2 = score(t, actions, soffice=True)
            assert r1["score"] == want, (t["id"], name, r1)
            assert r2["score"] == want, (t["id"], name, "alt", r2)


def test_build_is_deterministic():
    a = build.generate(7, only=set(BOM), count=3)
    b = build.generate(7, only=set(BOM), count=3)
    assert [canonical(x) for x in a[0] + a[1]] == [canonical(x) for x in b[0] + b[1]]


def test_project_split_three_sets(tmp_path):
    seeds = {"train": 11, "validation": 12, "heldout": 13}
    pool = split.project(BOM, seeds, {"train": 40, "validation": 10, "heldout": 20}, str(tmp_path))
    assert pool["overlap"]["ok"], pool["overlap"]["collisions"][:3]
    assert [pool[s]["count"] for s in split.SPLITS] == [40, 10, 20]
    ids = [set(pool[s]["ids"]) for s in split.SPLITS]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    # every family is in every split, and its index ranges follow one another
    for fam in BOM:
        a, b, c = (pool[s]["ranges"][fam] for s in split.SPLITS)
        assert a[1] >= 4 and b[1] >= 1 and c[1] >= 2
        assert b[0] == a[0] + a[1] and c[0] == b[0] + b[1]
    for s in split.SPLITS:
        assert len((tmp_path / s / "tasks.jsonl").read_text().splitlines()) == pool[s]["count"]
    assert split.main(["--family", ",".join(BOM), "--train-seed", "5", "--validation-seed", "5", "--heldout-seed", "6",
                       "--validation", "2", "--out", str(tmp_path / "x")]) == 2


def test_project_split_catches_a_shared_variant(tmp_path):
    """The same seed for validation as for training, with the same indices, repeats variants: rejected."""
    train = cases("bom_edit_qty", seed=11, count=4)
    val = cases("bom_edit_qty", seed=11, count=2)
    assert {c["kind"] for c in split.overlaps(train, val)} == {"instruction", "file", "params"}
