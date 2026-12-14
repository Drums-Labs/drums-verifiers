# Copied unchanged from drums experiments/ideogram-gui-edit/eval/scorer.py at 03331935 (branch exp/ideogram-gui-edit).
# Do not edit: a change is a new scorer version. The experiment calls this scorer "scorer-v2" (its VERSION below); in
# this library it is ui_state v3. See UI_STATE_VERSIONS in core.py for the mapping.
"""Scorer for next-screen prediction. Deterministic, auditable: OCR (tesseract) + rules + masked pixel metrics.

score(before, truth, pred, pair) -> dict with
  change_correct (bool), zero_collateral (bool), passed (bool), and the metrics behind them.

Definitions (pre-registered in PREREG.md):
  top bar        rows 0..27 (GNOME clock) are masked everywhere.
  R              true change region: union of the pair's change boxes (diff > 8/255, dilated 6 px at collection).
  O              outside region: not R, not top bar.
  collateral     on O, pixels whose max-channel |pred - truth| > 32/255; after a 2x2 opening, any connected blob of
                 >= 30 px is a collateral change. zero_collateral = no such blob.
  closer         on a key region K: mean|pred - truth| <= 0.5 * mean|before - truth| (the change happened there and
                 moved most of the way to the truth). Copy-the-input always fails it.
  change_correct closer on K, plus the slice's OCR rule (below).
  passed         change_correct and zero_collateral.
"""
import re
from difflib import SequenceMatcher

import numpy as np
from PIL import Image
from scipy import ndimage

TOPBAR = 28
COLLATERAL_THR = 32
COLLATERAL_MIN_PX = 30
CLOSER = 0.5
F1_MIN = 0.8
SEQ_MIN = 0.9
VERSION = "scorer-v2"   # v2: a step whose true screen does not change (chain noop) is judged on preservation alone


def arr(im):
    if isinstance(im, np.ndarray):
        return im
    return np.asarray(im.convert("RGB"))


def box_mask(shape, boxes, pad=0):
    m = np.zeros(shape[:2], bool)
    for x, y, w, h in boxes:
        m[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = True
    return m


def components(boxes):
    """Largest boxes first."""
    return sorted(boxes, key=lambda b: -b[2] * b[3])


# ---------------- OCR ----------------
_ocr_cache = {}


def ocr(img, box):
    import pytesseract
    x, y, w, h = box
    crop = Image.fromarray(img[max(0, y):y + h, max(0, x):x + w])
    if crop.width < 4 or crop.height < 4:
        return ""
    crop = crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.LANCZOS)
    g = np.asarray(crop.convert("L"))
    if g.mean() < 110:                      # dark themes: invert so text is dark on light
        crop = Image.fromarray(255 - g)
    else:
        crop = Image.fromarray(g)
    return pytesseract.image_to_string(crop, config="--psm 11")


def tokens(s):
    return [t for t in re.split(r"[^0-9A-Za-z.=%$:/+\-]+", s.lower()) if t and t not in ("-", ".", ":")]


def f1(a, b):
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    if not ca and not cb:
        return 1.0
    inter = sum((ca & cb).values())
    if inter == 0:
        return 0.0
    p, r = inter / max(1, sum(ca.values())), inter / max(1, sum(cb.values()))
    return 2 * p * r / (p + r)


# ---------------- pixel metrics ----------------

def masked_psnr(a, b, m):
    if m.sum() == 0:
        return float("inf")
    d = (a.astype(np.float64) - b.astype(np.float64))[m]
    mse = (d ** 2).mean()
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def masked_ssim(a, b, m):
    from skimage.metrics import structural_similarity
    if m.sum() == 0:
        return 1.0
    ga = np.asarray(Image.fromarray(a).convert("L"), np.float64)
    gb = np.asarray(Image.fromarray(b).convert("L"), np.float64)
    _, s = structural_similarity(ga, gb, data_range=255, full=True, win_size=7)
    return float(s[m].mean())


def closer(before, truth, pred, m):
    if m.sum() == 0:
        return False, 0.0, 0.0
    e = np.abs(pred.astype(np.int16) - truth.astype(np.int16))[m].mean()
    e0 = np.abs(before.astype(np.int16) - truth.astype(np.int16))[m].mean()
    return bool(e0 > 0 and e <= CLOSER * e0), float(e), float(e0)


# ---------------- main ----------------

def score(before, truth, pred, pair, use_ocr=True):
    before, truth, pred = arr(before), arr(truth), arr(pred)
    if pred.shape != truth.shape:
        pred = np.asarray(Image.fromarray(pred).resize((truth.shape[1], truth.shape[0]), Image.Resampling.LANCZOS))
    H, W = truth.shape[:2]
    boxes = [list(b) for b in (pair.get("boxes") or [])]
    R = box_mask(truth.shape, boxes)
    R[:TOPBAR] = False
    O = ~R
    O[:TOPBAR] = False

    # preservation
    d = np.abs(pred.astype(np.int16) - truth.astype(np.int16)).max(-1) > COLLATERAL_THR
    d &= O
    d = ndimage.binary_opening(d, structure=np.ones((2, 2)))
    lab, n = ndimage.label(d)
    sizes = ndimage.sum(d, lab, range(1, n + 1)) if n else []
    blobs = [int(s) for s in sizes if s >= COLLATERAL_MIN_PX]
    out = {
        "psnr_out": masked_psnr(pred, truth, O), "ssim_out": masked_ssim(pred, truth, O),
        "psnr_in": masked_psnr(pred, truth, R), "collateral_blobs": len(blobs),
        "collateral_px": int(sum(blobs)), "zero_collateral": len(blobs) == 0,
    }

    # change correctness
    kind, facts = pair["kind"], pair.get("facts", {})
    K = R
    if kind in ("checkbox", "radio") and facts.get("box"):
        # the control itself, if the true change touches it; otherwise the whole change region
        Kc = box_mask(truth.shape, [facts["box"]], pad=2) & R
        if Kc.any():
            K = Kc
    ok_closer, e, e0 = closer(before, truth, pred, K)
    out.update(closer=ok_closer, err_k=e, err_k_before=e0)
    rule, detail = "closer", {}
    ok_rule = True
    if use_ocr and boxes:
        comps = components(boxes)
        if kind in ("cell_value", "cell_formula", "type_text"):
            want = facts.get("value") if kind == "cell_value" else (
                facts.get("expected") if kind == "cell_formula" else facts.get("typed"))
            if want:
                wt = tokens(want)
                hits = []
                for b in comps[:6]:
                    tt = tokens(ocr(truth, b))
                    if all(t in tt for t in wt):
                        hits.append(b)
                if hits:
                    rule = "ocr_contains"
                    pts = [tokens(ocr(pred, b)) for b in hits]
                    ok_rule = all(all(t in pt for t in wt) for pt in pts)
                    detail = {"want": want, "n_regions": len(hits)}
                else:
                    rule, detail = "ocr_unverifiable", {"want": want}
            else:
                rule = "ocr_f1"
                tt = sum((tokens(ocr(truth, b)) for b in comps[:3]), [])
                pt = sum((tokens(ocr(pred, b)) for b in comps[:3]), [])
                detail = {"f1": f1(pt, tt)}
                ok_rule = detail["f1"] >= F1_MIN
        elif kind in ("checkbox", "radio"):
            rule = "closer_control"
        elif kind == "sort":
            rule = "ocr_sequence"
            b = comps[0]
            tt, pt = tokens(ocr(truth, b)), tokens(ocr(pred, b))
            detail = {"ratio": SequenceMatcher(None, pt, tt).ratio()}
            ok_rule = detail["ratio"] >= SEQ_MIN
        else:
            rule = "ocr_f1"
            big = [b for b in comps if b[2] * b[3] >= 400][:3] or comps[:1]
            tt = sum((tokens(ocr(truth, b)) for b in big), [])
            pt = sum((tokens(ocr(pred, b)) for b in big), [])
            detail = {"f1": f1(pt, tt), "n_truth_tokens": len(tt)}
            ok_rule = detail["f1"] >= F1_MIN
            title = (facts.get("new_dialogs") or [None])[0]
            if kind == "dialog_open" and title:
                tw = tokens(title)
                if tw and all(t in tt for t in tw):
                    detail["title"] = title
                    ok_rule = ok_rule and all(t in pt for t in tw)
    if not R.any():
        # The true next screen is unchanged (a chain step whose action had no visible effect). There is no change to
        # get right; the prediction passes if it leaves the whole screen alone (zero collateral over everything).
        rule, detail, ok_rule, ok_closer = "no_change", {}, True, True
    out.update(rule=rule, rule_detail=detail, rule_ok=bool(ok_rule))
    out["change_correct"] = bool(ok_closer and ok_rule)
    out["passed"] = bool(out["change_correct"] and out["zero_collateral"])
    out["scorer"] = VERSION
    return out
