"""The hard families (src/drums_tasks/families/hard.py), without a desktop: variants differ, the three levels rotate,
and the checker (primary and redundant) scores the oracle 1.0, every near miss 0.0 and a no-op 0.0.

    .venv-factory/bin/python -m pytest tests/test_hard.py      (needs the generator pins: t6/requirements-factory.txt)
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
    pytest.importorskip("pptx")

from test_d1 import SOFFICE, score  # noqa: E402

from drums_tasks import build, split  # noqa: E402
from drums_tasks.core import canonical  # noqa: E402

HARD = ["hard_reconcile", "hard_contacts_merge", "hard_report_assemble", "hard_inventory_valuation", "hard_log_triage"]


def cases(fam, seed=20261208, count=25, start=0):
    tasks, sols = build.generate(seed, only={fam}, count=count, start=start)
    return list(zip(tasks, sols))


@pytest.mark.parametrize("fam", HARD)
def test_variants_differ_and_levels_rotate(fam):
    cs = cases(fam)
    assert len({t["instruction"] for t, _ in cs}) == len(cs)
    assert len({canonical(s["params"]) for _, s in cs}) == len(cs)
    assert len({canonical(sorted(split.seeded_files(t).items())) for t, _ in cs}) == len(cs)
    assert [s["params"]["level"] for _, s in cs] == [1 + i % 5 for i in range(len(cs))]
    for t, s in cs:
        assert len(s["near_misses"]) >= 3, t["id"]
        assert len({m["name"] for m in s["near_misses"]}) == len(s["near_misses"])


@pytest.mark.parametrize("fam", HARD)
def test_oracle_passes_near_misses_and_noop_fail(fam):
    for t, s in cases(fam):
        for name, actions, want in [("oracle", s["oracle"], 1.0), ("noop", [], 0.0)] + \
                [(m["name"], m["actions"], 0.0) for m in s["near_misses"]]:
            r1, r2 = score(t, actions)
            assert r1["score"] == want, (t["id"], name, r1)
            assert r2["score"] == want, (t["id"], name, "alt", r2)


@pytest.mark.skipif(not SOFFICE, reason="soffice not installed")
@pytest.mark.parametrize("fam", ["hard_report_assemble", "hard_inventory_valuation"])
def test_office_oracles_through_libreoffice(fam):
    for t, s in cases(fam, count=3):
        r1, r2 = score(t, s["oracle"], soffice=True)
        assert r1["score"] == 1.0 and r2["score"] == 1.0, (t["id"], r1, r2)
