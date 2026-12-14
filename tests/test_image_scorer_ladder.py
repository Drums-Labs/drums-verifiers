"""The sanity ladder gate, and ui_state v3's recorded results on the fresh ladder (it fails the gate)."""
import os
from pathlib import Path

import pytest

if not os.environ.get("DRUMS_REQUIRE_IMAGES"):
    pytest.importorskip("scipy")      # the package imports its image extra; the ladder itself needs only the stdlib
from drums_image_verifiers import ladder  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "ladder" / "fresh-s7-ui-state-v3.jsonl.gz"


def test_the_fixture_is_the_experiments_fresh_ladder_table():
    rows = ladder.load(FIXTURE)
    assert len({r["unit"] for r in rows}) == 741
    assert sum(1 for r in rows if r["rung"] == "copyin" and not r["changes"]) == 26
    # results/ladder-val.md at 74e10368, "Fresh ladder (seed 7), scorer-v2" (ui_state v3)
    assert ladder.totals(rows) == {
        "truth": (741, 741), "jpeg90": (3, 741), "shift1": (251, 583), "copyin": (0, 715), "paste": (0, 715),
        "textswap": (6, 77), "textswap-word": (26, 96), "titleswap": (32, 97), "titleswap-word": (43, 77)}


def test_ui_state_v3_fails_the_gate_on_the_swap_rungs():
    g = ladder.gate(ladder.load(FIXTURE))
    assert not g["passed"]
    failed = {f.split(" / ")[0] for f in g["failures"]}
    assert failed == {"textswap", "textswap-word", "titleswap", "titleswap-word"}


def test_a_scorer_that_gets_every_rung_right_passes_and_undecidable_units_are_never_passes():
    rows = ladder.load(FIXTURE)
    right = [{**r, "passed": r["rung"] == "truth" or (r["rung"] == "copyin" and not r["changes"])} for r in rows]
    assert ladder.gate(right)["passed"]
    # a unit the scorer cannot decide is left out and counted, even if the scorer also said "passed"
    undecided = [{**r, "passed": True, "decidable": False} if r["rung"] == "textswap" and r["slice"] == "typing" else r
                 for r in right]
    g = ladder.gate(undecided)
    assert g["passed"] and g["rungs"]["textswap"]["typing"]["undecidable"] > 0
    one_bad = [dict(r) for r in right]
    next(r for r in one_bad if r["rung"] == "truth")["passed"] = False
    assert "truth" in ladder.gate(one_bad)["failures"][0]


def test_a_missing_rung_fails_the_gate():
    rows = [r for r in ladder.load(FIXTURE) if r["rung"] != "paste"]
    assert "paste: no units scored" in ladder.gate(rows)["failures"]
