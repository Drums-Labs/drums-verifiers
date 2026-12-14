"""The sanity ladder: the gate any next-screen image scorer must pass before it scores model output.

Each ladder unit is a validation screen pair (input, true next screen). The ladder replaces the model's output with
images whose right answer is known, then scores them with the candidate scorer:

    rung            image scored as the output                                          a correct scorer
    truth           the true next screen                                                passes it
    jpeg90          the truth saved as JPEG quality 90                                  (reported)
    shift1          the truth with one textured 160x48 window outside the change moved  (reported)
                    1 px right
    copyin          the unit's own input screen                                         fails it
    paste           the truth with the change region pasted back from the input         fails it
    textswap        the truth with the typed text's glyphs rotated one position         fails it
                    (same font, same place, other text), the whole phrase located
    textswap-word   the same, on the first OCR word matching any wanted token           fails it
    titleswap       the truth with a new dialog title's glyphs rotated                  fails it
    titleswap-word  the same, on the first matching word                                fails it

Gate (the ideogram-gui-edit experiment's, PREREG "scorer-v3 revision"): the truth passes every decidable unit, and
every must-fail rung passes no unit, in every slice. Units whose true screen does not change are left out of the
must-fail rungs (there is nothing to get wrong). A unit the scorer declares undecidable is left out and counted, never
passed. Model VAE and JPEG round-trips are reported, not gated: zero-collateral fails most of them by design.

The fixture tests/fixtures/ladder/fresh-s7-ui-state-v3.jsonl.gz holds ui_state v3's per-unit results on the fresh
ladder (seed 7, 741 units, experiment commit 74e10368, results/ladder-val.md). ui_state v3 fails this gate.
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

MUST_PASS = ("truth",)
MUST_FAIL = ("copyin", "paste", "textswap", "textswap-word", "titleswap", "titleswap-word")
REPORTED = ("jpeg90", "shift1", "vae-flux2", "vae-sd35", "vae-ideogram")


def load(path: str | Path) -> list[dict]:
    """Rows {unit, rung, slice, changes, passed, change_correct, zero_collateral[, decidable]} from .jsonl(.gz)."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def gate(rows: Iterable[dict]) -> dict:
    """{passed, failures: [plain reasons], rungs: {rung: {slice: {n, passed, undecidable}}}}."""
    table: dict = defaultdict(lambda: defaultdict(lambda: {"n": 0, "passed": 0, "undecidable": 0}))
    for r in rows:
        rung = r["rung"]
        if rung in MUST_FAIL and not r.get("changes", True):
            continue
        cell = table[rung][r["slice"]]
        if r.get("decidable", True) is False:
            cell["undecidable"] += 1
            continue
        cell["n"] += 1
        cell["passed"] += bool(r["passed"])
    failures = []
    for rung in MUST_PASS + MUST_FAIL:
        if rung not in table:
            failures.append(f"{rung}: no units scored")
            continue
        for sl, c in sorted(table[rung].items()):
            if rung in MUST_PASS and c["passed"] < c["n"]:
                failures.append(f"{rung} / {sl}: passed {c['passed']} of {c['n']}, must pass all")
            if rung in MUST_FAIL and c["passed"]:
                failures.append(f"{rung} / {sl}: passed {c['passed']} of {c['n']}, must pass none")
    return {"passed": not failures, "failures": failures,
            "rungs": {k: {s: dict(c) for s, c in v.items()} for k, v in table.items()}}


def totals(rows: Iterable[dict]) -> dict[str, tuple[int, int]]:
    """rung -> (passed, n), must-fail rungs without the no-change units (the experiment's report table)."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["rung"] in MUST_FAIL and not r.get("changes", True) or r.get("decidable", True) is False:
            continue
        out[r["rung"]][0] += bool(r["passed"])
        out[r["rung"]][1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}
