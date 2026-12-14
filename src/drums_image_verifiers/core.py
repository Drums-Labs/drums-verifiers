"""The verifier library: dispatch, the four built-in kinds, custom verifiers and the readiness gate."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from . import screen_scorer_v1 as screen
from . import screen_scorer_v2
from . import screen_scorer_v3

# ui_state versions: the experiment's eval/scorer.py at each commit, copied unchanged. v3 is the default; v1 and v2 stay
# so old scores can be reproduced. The library's version and the experiment's own name for a scorer differ, so every
# result carries both, with the commit:
#
#   ui_state   info["scorer"]   info["experiment_scorer"]   info["scorer_commit"]   what changed
#   v1         scorer-v1        scorer-v1                   536a29d0                the experiment's first scorer
#   v2         scorer-v2        scorer-v1 (unchanged name)  4b3c0313                checkbox/radio key-region fallback
#   v3         ui_state-v3      scorer-v2                   03331935                unchanged true screen: preservation only
#
# info["scorer"] keeps its earlier values for v1 and v2; from v3 on it is "ui_state-v<n>", never the experiment's name.
UI_STATE_VERSIONS = {
    1: (screen, "scorer-v1", "scorer-v1", "536a29d0"),
    2: (screen_scorer_v2, "scorer-v2", "scorer-v1", "4b3c0313"),
    3: (screen_scorer_v3, "ui_state-v3", "scorer-v2", "03331935"),
}
UI_STATE_DEFAULT = 3

Img = Any  # PIL.Image.Image | np.ndarray | str | Path


class VerifierError(ValueError):
    """A task or a verifier that cannot be scored (bad options, missing target): never a model failure."""


def as_array(img: Img) -> np.ndarray:
    if isinstance(img, np.ndarray):
        a = img
    elif isinstance(img, (str, Path)):
        with Image.open(img) as im:
            a = np.asarray(im.convert("RGB"))
    elif isinstance(img, Image.Image):
        a = np.asarray(img.convert("RGB"))
    else:
        raise VerifierError(f"not an image: {type(img).__name__}")
    if a.ndim != 3 or a.shape[2] != 3:
        raise VerifierError("images must be RGB")
    return a


def _fit(output: np.ndarray, like: np.ndarray) -> np.ndarray:
    """The output at the target's size (a model may return another size; it is resized, never padded)."""
    if output.shape == like.shape:
        return output
    return np.asarray(Image.fromarray(output).resize((like.shape[1], like.shape[0]), Image.Resampling.LANCZOS))


def _boxes(v: Any, name: str = "boxes") -> list[list[int]]:
    if not isinstance(v, list) or not all(isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(x, int) and x >= 0 for x in b) for b in v):
        raise VerifierError(f"{name} must be a list of [x, y, w, h] boxes in pixels")
    return [list(b) for b in v]


def _result(ok: bool, **info) -> dict:
    return {"score": 1.0 if ok else 0.0, "info": info}


# ------------------------------------------------------------------------------------------------ ui_state
def _ui_state(input, output, expected, *, version: int = UI_STATE_DEFAULT, **opts) -> dict:
    """The next-screen check of the ideogram-gui-edit experiment (its eval/scorer.py; see UI_STATE_VERSIONS): the
    change happened in the true change region (closer to the truth than the input was, plus the action's OCR rule),
    and nothing changed outside it (no collateral blob). expected: target, boxes, kind, facts.

    v2 differs from v1 only for checkbox and radio actions whose control box the true change does not touch: v1 then
    scored the control box alone, v2 scores the whole change region. v3 differs from v2 only when the true screen does
    not change (no change region): v3 passes an output that leaves the whole screen alone; v2 failed every output."""
    if input is None:
        raise VerifierError("ui_state needs the input screen")
    if version not in UI_STATE_VERSIONS:
        raise VerifierError(f"ui_state version must be one of {sorted(UI_STATE_VERSIONS)}")
    mod, name, exp_name, commit = UI_STATE_VERSIONS[version]
    pair = {"boxes": _boxes(expected.get("boxes", [])), "kind": expected.get("kind", ""), "facts": expected.get("facts", {})}
    s = mod.score(as_array(input), as_array(expected["target"]), as_array(output), pair, use_ocr=opts.get("ocr", True))
    info = {k: v for k, v in s.items() if k not in ("passed",)}
    info["scorer"], info["experiment_scorer"], info["scorer_commit"] = name, exp_name, commit
    info["ui_state_version"] = version
    for k in ("psnr_out", "psnr_in"):
        if isinstance(info.get(k), float) and math.isinf(info[k]):
            info[k] = None  # JSON has no infinity: identical pixels
    return _result(bool(s["passed"]), **info)


# ------------------------------------------------------------------------------------------------ masked_preservation
def _masked_preservation(input, output, expected, *, threshold: int = screen.COLLATERAL_THR, min_blob_px: int = screen.COLLATERAL_MIN_PX,
                         ssim_min: float | None = None, ignore_top_rows: int = 0, **_) -> dict:
    """Nothing changed outside the edit region: on every pixel outside `expected.boxes`, compared with the target
    (or with the input when there is no target), no blob of at least `min_blob_px` pixels differs by more than
    `threshold`/255, and, if `ssim_min` is set, the masked SSIM is at least that."""
    ref = expected.get("target", input)
    if ref is None:
        raise VerifierError("masked_preservation needs a target or an input")
    ref = as_array(ref)
    out = _fit(as_array(output), ref)
    R = screen.box_mask(ref.shape, _boxes(expected.get("boxes", [])))
    O = ~R
    O[:ignore_top_rows] = False
    from scipy import ndimage
    d = (np.abs(out.astype(np.int16) - ref.astype(np.int16)).max(-1) > threshold) & O
    d = ndimage.binary_opening(d, structure=np.ones((2, 2)))
    lab, n = ndimage.label(d)
    sizes = ndimage.sum(d, lab, range(1, n + 1)) if n else []
    blobs = [int(s) for s in sizes if s >= min_blob_px]
    ssim = screen.masked_ssim(out, ref, O) if ssim_min is not None else None
    ok = not blobs and (ssim_min is None or ssim >= ssim_min)
    return _result(ok, collateral_blobs=len(blobs), collateral_px=int(sum(blobs)), ssim_out=ssim, outside_px=int(O.sum()))


# ------------------------------------------------------------------------------------------------ ocr_region
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _ocr_region(input, output, expected, *, box=None, text=None, mode: str = "contains", f1_min: float = screen.F1_MIN, **_) -> dict:
    """The text in a region of the output: `contains` (every token of `text` is read there), `exact` (the region
    reads `text`, whitespace and case ignored) or `f1` (token F1 against `text` at least `f1_min`). If the target
    itself does not read as `text`, the task is unverifiable, not a pass: VerifierError."""
    box = box if box is not None else expected.get("box")
    text = text if text is not None else expected.get("text")
    if box is None or not isinstance(text, str) or not text.strip():
        raise VerifierError("ocr_region needs a box and the expected text")
    (box,) = _boxes([box], "box")
    if mode not in ("contains", "exact", "f1"):
        raise VerifierError("mode must be contains, exact or f1")

    def ok_for(img: np.ndarray) -> tuple[bool, str, float]:
        got = screen.ocr(img, box)
        want, have = screen.tokens(text), screen.tokens(got)
        f1 = screen.f1(have, want)
        if mode == "contains":
            return all(t in have for t in want), got, f1
        if mode == "exact":
            return _norm(" ".join(have)) == _norm(" ".join(want)), got, f1
        return f1 >= f1_min, got, f1

    if expected.get("target") is not None:
        t_ok, _, _ = ok_for(as_array(expected["target"]))
        if not t_ok:
            raise VerifierError("the target itself does not read as the expected text: the task cannot be verified by OCR")
    ok, got, f1 = ok_for(as_array(output))
    return _result(ok, read=got.strip()[:500], f1=round(f1, 4), mode=mode)


# ------------------------------------------------------------------------------------------------ palette
def _hex(c: str) -> np.ndarray:
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", c.strip())
    if not m:
        raise VerifierError(f"not a hex colour: {c!r}")
    return np.array([int(m.group(1)[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


def _palette(input, output, expected, *, box=None, colors=None, max_distance: float = 24.0, min_share: float = 0.05, **_) -> dict:
    """Brand colours: inside `box` (default the whole image), each hex in `colors` covers at least `min_share` of the
    pixels within `max_distance` (Euclidean RGB, 0-441)."""
    colors = colors if colors is not None else expected.get("colors")
    if not isinstance(colors, list) or not colors:
        raise VerifierError("palette needs a list of hex colours")
    img = as_array(output)
    if expected.get("target") is not None:
        img = _fit(img, as_array(expected["target"]))
    box = box if box is not None else expected.get("box")
    if box is not None:
        ((x, y, w, h),) = _boxes([box], "box")
        img = img[y:y + h, x:x + w]
    px = img.reshape(-1, 3).astype(np.float64)
    if not len(px):
        raise VerifierError("the box is empty")
    shares = {}
    for c in colors:
        share = float((np.linalg.norm(px - _hex(c), axis=1) <= max_distance).mean())
        shares[c] = round(share, 4)
    return _result(all(s >= min_share for s in shares.values()), shares=shares)


KINDS: dict[str, Callable[..., dict]] = {
    "ui_state": _ui_state,
    "masked_preservation": _masked_preservation,
    "ocr_region": _ocr_region,
    "palette": _palette,
}


def _valid(r: Any, who: str) -> dict:
    if not isinstance(r, dict) or set(r) - {"score", "info"} or "score" not in r:
        raise VerifierError(f"{who} must return {{'score': 0 or 1, 'info': {{...}}}}")
    s = r["score"]
    if isinstance(s, bool):
        s = float(s)
    if s not in (0, 1):
        raise VerifierError(f"{who} must score 0 or 1")
    info = r.get("info", {})
    if not isinstance(info, dict):
        raise VerifierError(f"{who}'s info must be a dict")
    return {"score": float(s), "info": info}


def check(kind: str | Callable[..., dict], input: Img | None, output: Img, expected: dict, **opts) -> dict:
    """Score one output. `kind` is a built-in name or a custom verifier from load_custom."""
    if not isinstance(expected, dict):
        raise VerifierError("expected must be a dict")
    if callable(kind):
        return _valid(kind(input, output, expected, **opts), "a custom verifier")
    fn = KINDS.get(kind)
    if fn is None:
        raise VerifierError(f"unknown verifier {kind!r}; built in: {', '.join(KINDS)}")
    return _valid(fn(input, output, expected, **opts), kind)


def load_custom(source: str, name: str = "verify") -> Callable[..., dict]:
    """A client's verifier from its source: a module that defines `verify(input, output, expected, **opts)`.

    This only loads the code; it is not a sandbox. Drums runs custom verifiers in the scoring container, never on the
    console or the launcher host."""
    ns: dict[str, Any] = {"__name__": "drums_custom_verifier"}
    exec(compile(source, "<custom verifier>", "exec"), ns)  # noqa: S102 - by design, in the scoring container
    fn = ns.get(name)
    if not callable(fn):
        raise VerifierError(f"the custom verifier must define a function named {name}")
    return fn


def ready_check(kind: str | Callable[..., dict], input: Img | None, expected: dict, **opts) -> dict:
    """The gate before a task is ready (tasks.gold_passed, noop_failed, repeat_agreed): the target scores 1, the
    unchanged input scores 0 (for text-to-image, a blank image), and a second call gives the same result."""
    target = expected.get("target")
    if target is None:
        raise VerifierError("a task needs its target image to be checked")
    gold = check(kind, input, target, expected, **opts)
    noop_img = input if input is not None else np.zeros_like(as_array(target))
    noop = check(kind, input, noop_img, expected, **opts)
    again = check(kind, input, target, expected, **opts)
    return {"gold_passed": gold["score"] == 1.0, "noop_failed": noop["score"] == 0.0,
            "repeat_agreed": again == gold, "gold": gold["info"], "noop": noop["info"]}
