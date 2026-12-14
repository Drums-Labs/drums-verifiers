"""drums_image_verifiers on small synthetic screens: each check passes the target, fails the unchanged input, and
refuses a task it cannot verify. OCR cases need the tesseract binary and are skipped without it."""
import os
import shutil

import numpy as np
import pytest

REQUIRE = os.environ.get("DRUMS_REQUIRE_IMAGES") == "1"   # the CI image job: fail instead of skipping
if not REQUIRE:
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from drums_image_verifiers import VerifierError, check, load_custom, ready_check  # noqa: E402

HAS_OCR = shutil.which("tesseract") is not None
try:
    import pytesseract  # noqa: F401
except ImportError:
    HAS_OCR = False
if REQUIRE:
    assert HAS_OCR, "DRUMS_REQUIRE_IMAGES=1 but tesseract or pytesseract is missing"
needs_ocr = pytest.mark.skipif(not HAS_OCR, reason="tesseract is not installed")

W, H = 320, 200
BOX = [100, 60, 120, 60]          # the change region


def screen(fill=(255, 255, 255)):
    im = Image.new("RGB", (W, H), (240, 240, 240))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 27], fill=(30, 30, 30))          # a top bar, masked by ui_state
    d.rectangle([BOX[0], BOX[1], BOX[0] + BOX[2] - 1, BOX[1] + BOX[3] - 1], fill=fill)
    d.rectangle([10, 150, 60, 190], fill=(0, 90, 200))       # a fixed widget outside the change
    return np.asarray(im)


BEFORE = screen()
AFTER = screen(fill=(20, 160, 60))


def collateral(img):
    out = img.copy()
    out[150:190, 10:60] = (200, 30, 30)                       # the widget outside the change region changed colour
    return out


def exp(**kw):
    return {"target": AFTER, "boxes": [BOX], "kind": "toolbar_toggle", "facts": {}, **kw}


def test_ui_state_passes_the_truth_and_fails_copy_and_collateral():
    assert check("ui_state", BEFORE, AFTER, exp(), ocr=False)["score"] == 1.0
    copy = check("ui_state", BEFORE, BEFORE, exp(), ocr=False)
    assert copy["score"] == 0.0 and copy["info"]["closer"] is False
    bad = check("ui_state", BEFORE, collateral(AFTER), exp(), ocr=False)
    assert bad["score"] == 0.0 and bad["info"]["collateral_blobs"] == 1
    assert (bad["info"]["scorer"], bad["info"]["experiment_scorer"], bad["info"]["scorer_commit"]) == \
        ("ui_state-v3", "scorer-v2", "03331935")


def test_ui_state_versions_differ_only_where_the_control_box_misses_the_change():
    # a checkbox whose control box lies outside the true change: v1 scores that box alone, where nothing changed, so
    # even the truth fails; v2 falls back to the whole change region
    far = {"box": [10, 150, 20, 20]}
    e = exp(kind="checkbox", facts=far)
    v1 = check("ui_state", BEFORE, AFTER, e, ocr=False, version=1)
    v2 = check("ui_state", BEFORE, AFTER, e, ocr=False, version=2)
    assert v1["info"]["scorer"] == "scorer-v1" and v2["info"]["scorer"] == "scorer-v2"
    assert (v1["score"], v2["score"]) == (0.0, 1.0)
    # where the control box touches the change, both agree
    near = exp(kind="checkbox", facts={"box": [BOX[0] + 5, BOX[1] + 5, 20, 20]})
    for out in (AFTER, BEFORE, collateral(AFTER)):
        assert check("ui_state", BEFORE, out, near, ocr=False, version=1)["score"] == check("ui_state", BEFORE, out, near, ocr=False, version=2)["score"]
    with pytest.raises(VerifierError, match="version"):
        check("ui_state", BEFORE, AFTER, e, version=4)


def test_ui_state_v3_judges_an_unchanged_true_screen_on_preservation_alone():
    # a step whose true next screen is the screen it started from: no change region
    same = {"target": BEFORE, "boxes": [], "kind": "menu_open", "facts": {}}
    v2 = check("ui_state", BEFORE, BEFORE, same, ocr=False, version=2)
    v3 = check("ui_state", BEFORE, BEFORE, same, ocr=False, version=3)
    assert (v2["score"], v3["score"]) == (0.0, 1.0) and v3["info"]["rule"] == "no_change"
    assert check("ui_state", BEFORE, collateral(BEFORE), same, ocr=False, version=3)["score"] == 0.0
    # with a change region, v3 is v2
    for out in (AFTER, BEFORE, collateral(AFTER)):
        assert check("ui_state", BEFORE, out, exp(), ocr=False, version=2)["score"] == \
            check("ui_state", BEFORE, out, exp(), ocr=False, version=3)["score"]


def test_every_ui_state_result_names_the_library_version_and_the_experiments_scorer():
    seen = {v: check("ui_state", BEFORE, AFTER, exp(), ocr=False, version=v)["info"] for v in (1, 2, 3)}
    assert {v: (i["ui_state_version"], i["scorer"], i["experiment_scorer"], i["scorer_commit"]) for v, i in seen.items()} == {
        1: (1, "scorer-v1", "scorer-v1", "536a29d0"),
        2: (2, "scorer-v2", "scorer-v1", "4b3c0313"),
        3: (3, "ui_state-v3", "scorer-v2", "03331935")}
    assert check("ui_state", BEFORE, AFTER, exp(), ocr=False)["info"]["ui_state_version"] == 3


def test_ui_state_ignores_the_top_bar():
    clock = AFTER.copy()
    clock[5:20, 250:300] = 255
    assert check("ui_state", BEFORE, clock, exp(), ocr=False)["score"] == 1.0


def test_ready_check_is_the_task_gate():
    r = ready_check("ui_state", BEFORE, exp(), ocr=False)
    assert (r["gold_passed"], r["noop_failed"], r["repeat_agreed"]) == (True, True, True)


def test_masked_preservation():
    e = {"target": AFTER, "boxes": [BOX]}
    assert check("masked_preservation", BEFORE, AFTER, e)["score"] == 1.0
    # any change inside the box is allowed
    inside = AFTER.copy(); inside[70:100, 110:200] = 0
    assert check("masked_preservation", BEFORE, inside, e)["score"] == 1.0
    r = check("masked_preservation", BEFORE, collateral(AFTER), e)
    assert r["score"] == 0.0 and r["info"]["collateral_px"] == 2000
    # small noise under the threshold is not a change
    noisy = np.clip(AFTER.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    assert check("masked_preservation", BEFORE, noisy, e)["score"] == 1.0
    assert check("masked_preservation", BEFORE, AFTER, e, ssim_min=0.99)["info"]["ssim_out"] > 0.99


def test_masked_preservation_resizes_a_different_sized_output():
    big = np.asarray(Image.fromarray(AFTER).resize((W * 2, H * 2), Image.Resampling.NEAREST))
    assert check("masked_preservation", BEFORE, big, {"target": AFTER, "boxes": [BOX]})["score"] == 1.0


def test_palette():
    e = {"target": AFTER, "box": BOX, "colors": ["#14a03c"]}
    assert check("palette", BEFORE, AFTER, e)["score"] == 1.0
    assert check("palette", BEFORE, BEFORE, e)["score"] == 0.0
    with pytest.raises(VerifierError, match="hex"):
        check("palette", BEFORE, AFTER, {**e, "colors": ["green"]})


def test_custom_verifier_in_a_few_lines():
    src = (
        "import numpy as np\n"
        "def verify(input, output, expected, **opts):\n"
        "    g = np.asarray(output)[60:120, 100:220, 1].mean()\n"
        "    return {'score': float(g > 100 and g < 200), 'info': {'green': float(g)}}\n"
    )
    v = load_custom(src)
    assert check(v, BEFORE, AFTER, exp())["score"] == 1.0
    assert ready_check(v, BEFORE, exp())["noop_failed"] is True


def test_bad_verifiers_and_tasks_are_refused():
    with pytest.raises(VerifierError, match="unknown verifier"):
        check("vibes", BEFORE, AFTER, exp())
    with pytest.raises(VerifierError, match="must define"):
        load_custom("x = 1\n")
    with pytest.raises(VerifierError, match="score 0 or 1"):
        check(load_custom("def verify(i, o, e, **k):\n    return {'score': 0.5}\n"), BEFORE, AFTER, exp())
    with pytest.raises(VerifierError, match="boxes"):
        check("masked_preservation", BEFORE, AFTER, {"target": AFTER, "boxes": [[1, 2, 3]]})
    with pytest.raises(VerifierError, match="target"):
        ready_check("ui_state", BEFORE, {"boxes": [BOX]})


def text_screen(word: str | None):
    im = Image.new("RGB", (W, H), (255, 255, 255))
    if word:
        try:
            font = ImageFont.load_default(size=28)
        except TypeError:  # pillow < 10.1
            font = ImageFont.load_default()
        ImageDraw.Draw(im).text((40, 80), word, fill=(0, 0, 0), font=font)
    return np.asarray(im)


TEXT_BOX = [20, 60, 280, 70]


@needs_ocr
def test_ocr_region_reads_the_box():
    target = text_screen("Revenue 42")
    e = {"target": target, "box": TEXT_BOX, "text": "Revenue 42"}
    assert check("ocr_region", text_screen(None), target, e)["score"] == 1.0
    assert check("ocr_region", text_screen(None), text_screen("Margin 17"), e)["score"] == 0.0
    r = ready_check("ocr_region", text_screen(None), e)
    assert (r["gold_passed"], r["noop_failed"], r["repeat_agreed"]) == (True, True, True)


@needs_ocr
def test_ocr_region_refuses_a_target_that_does_not_read():
    with pytest.raises(VerifierError, match="cannot be verified"):
        check("ocr_region", None, text_screen("Revenue 42"), {"target": text_screen(None), "box": TEXT_BOX, "text": "Revenue 42"})
