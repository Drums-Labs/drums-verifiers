"""CAD parts (FreeCAD): short, verifiable edits of a parametric part, saved as .FCStd or exported as STEP.

The starting model is built inside the desktop at setup time by `freecadcmd` from a script the task seeds (so the
file is FreeCAD's own, and opens cleanly in the GUI): a PartDesign Body with a fully constrained rectangle sketch
(constraints named `length` and `width`) padded to a thickness, and, depending on the family, a second sketch for a
pocket, a few Part boxes with labels, or a spreadsheet whose alias drives the pad length. The script is the seeded
file, so the split's file check compares it.

- cad_save_as: save the model under a new name in the same folder (short).
- cad_box_dim: set one dimension of a labelled box (short).
- cad_pad_length: set the pad's length (short).
- cad_rename: rename a feature (its label) (short).
- cad_sketch_dim: change a named sketch constraint and recompute (medium).
- cad_add_pad: pad an existing sketch (medium).
- cad_add_pocket: pocket a second sketch into the pad (medium).
- cad_sheet_param: change the spreadsheet value that drives the pad, recompute (medium).
- cad_export_step: export the body as STEP (medium).

The checks are drums_cad kinds (`fcstd`, `step`, `all`): object types, properties, labels, the Body's feature order,
named constraints, spreadsheet cells and aliases, expressions, recompute state, and for STEP the header, the number
of solids and the bounding box of the vertices. Never pixels. The reference solutions run `freecadcmd` in the
desktop; the instructions are for a GUI agent."""
from __future__ import annotations

import json

from ..core import HOME, Spec, phrase, pick, sha256, write_file_steps
from .lib import tilde

VERIFIER = "drums_cad"
FREECADCMD = "freecadcmd"
DIRS = [f"{HOME}/Documents", f"{HOME}/Desktop"]
PARTS = ["bracket", "plate", "mount", "spacer", "flange", "base", "cover", "shim", "clamp", "tab"]
TOL = 1e-4
SHORT, MEDIUM = {"horizon": "short"}, {"horizon": "medium"}

# Runs under freecadcmd. MODEL (a JSON object) is appended after it: build(MODEL) makes the document and saves it.
BUILDER = r'''
import FreeCAD as App
import Part
import Sketcher

V = App.Vector


# the only calls that depend on the FreeCAD version (written against 26.3)
def xy_plane(body):
    return [f for f in body.Origin.OriginFeatures if f.Role == "XY_Plane"][0]


def attach(sk, plane):
    sk.AttachmentSupport = (plane, [""])
    sk.MapMode = "FlatFace"


def rect(sk, x0, y0, x1, y1, names=None, anchor=True):
    pts = [V(x0, y0, 0), V(x1, y0, 0), V(x1, y1, 0), V(x0, y1, 0)]
    g0 = sk.GeometryCount
    for i in range(4):
        sk.addGeometry(Part.LineSegment(pts[i], pts[(i + 1) % 4]), False)
    for i in range(4):
        sk.addConstraint(Sketcher.Constraint("Coincident", g0 + i, 2, g0 + (i + 1) % 4, 1))
    sk.addConstraint(Sketcher.Constraint("Horizontal", g0))
    sk.addConstraint(Sketcher.Constraint("Horizontal", g0 + 2))
    sk.addConstraint(Sketcher.Constraint("Vertical", g0 + 1))
    sk.addConstraint(Sketcher.Constraint("Vertical", g0 + 3))
    if anchor:
        sk.addConstraint(Sketcher.Constraint("Coincident", g0, 1, -1, 1))
    else:
        sk.addConstraint(Sketcher.Constraint("DistanceX", -1, 1, g0, 1, x0))
        sk.addConstraint(Sketcher.Constraint("DistanceY", -1, 1, g0, 1, y0))
    c = sk.addConstraint(Sketcher.Constraint("DistanceX", g0, 1, g0, 2, x1 - x0))
    if names:
        sk.renameConstraint(c, names[0])
    c = sk.addConstraint(Sketcher.Constraint("DistanceY", g0 + 1, 1, g0 + 1, 2, y1 - y0))
    if names:
        sk.renameConstraint(c, names[1])


def build(m):
    doc = App.newDocument(m["doc"])
    p = m.get("plate")
    if p:
        body = doc.addObject("PartDesign::Body", "Body")
        body.Label = p.get("body_label", "Body")
        xy = xy_plane(body)
        sk = body.newObject("Sketcher::SketchObject", "Sketch")
        attach(sk, xy)
        rect(sk, 0, 0, p["L"], p["W"], ("length", "width"))
        sk.Label = p.get("sketch_label", "Sketch")
        if p.get("pad", True):
            pad = body.newObject("PartDesign::Pad", "Pad")
            pad.Profile = sk
            pad.Length = p["T"]
            pad.Label = p.get("pad_label", "Pad")
            sk.Visibility = False
        h = p.get("hole")
        if h:
            sk2 = body.newObject("Sketcher::SketchObject", "Sketch001")
            attach(sk2, xy)
            sk2.AttachmentOffset = App.Placement(V(0, 0, p["T"]), App.Rotation())
            rect(sk2, h[0], h[1], h[2], h[3], ("hole_length", "hole_width"), anchor=False)
        doc.recompute()
        s = m.get("sheet")
        if s:
            sh = doc.addObject("Spreadsheet::Sheet", "Params")
            for ref, (label, value, alias) in sorted(s.items()):
                col, row = ref[0], ref[1:]
                sh.set("A" + row, label)
                sh.set(ref, str(value))
                sh.setAlias(ref, alias)
            doc.recompute()
            doc.getObject("Pad").setExpression("Length", "Params." + s["B1"][2])
    for b in m.get("boxes", []):
        o = doc.addObject("Part::Box", b["name"])
        o.Label = b["label"]
        o.Length, o.Width, o.Height = b["L"], b["W"], b["H"]
        o.Placement = App.Placement(V(*b["pos"]), App.Rotation())
    doc.recompute()
    doc.saveAs(m["path"])
'''

# Runs under freecadcmd: open the document, then the action's own lines.
EDIT = r'''
import FreeCAD as App
import Part
import Sketcher

doc = App.openDocument(PATH)
o = doc.getObject
'''


def _seed(path, model):
    return BUILDER + "\nimport json\nbuild(json.loads(" + repr(json.dumps(model, sort_keys=True)) + "))\n"


def _script_path(text):
    return f"/tmp/drums-cad/{sha256(text.encode())[:12]}.py"


def fc(path, body):
    """Actions: write a freecadcmd script that opens `path` and runs `body` (lines of Python), and run it."""
    text = EDIT.replace("PATH", repr(path)) + body.strip() + "\n"
    sp = _script_path(text)
    return write_file_steps(sp, text.encode()) + [{"type": "execute", "command": [FREECADCMD, sp], "shell": False}]


def _write(path, data: bytes):
    return write_file_steps(path, data)


def _setup(model):
    """files and extra setup steps that build the model with freecadcmd inside the desktop."""
    text = _seed(model["path"], model)
    sp = _script_path(text)
    steps = [{"type": "execute", "parameters": {"command": [FREECADCMD, sp], "shell": False}}]
    return {sp: text.encode()}, steps


def _allow(path):
    d = path.rsplit("/", 1)[0]
    # the model is made at setup (not in the manifest), and a GUI save keeps a backup next to it
    return [path, f"{d}/*.FCBak", f"{d}/*.FCStd[0-9]*"]


def _spec(family, instr, model, check, oracle, nm, params, difficulty, extra_allow=()):
    files, steps = _setup(model)
    path = model["path"]
    return Spec(family=family, app="freecad", instruction=instr, files=files, extra_setup=steps, check=check,
                oracle=oracle, near_misses=nm, open_cmd=["freecad", path], allow=[*_allow(path), *extra_allow],
                settle_s=25, params={**params, "model": model}, difficulty=difficulty, verifier=VERIFIER)


def _check(o):
    return o


def _fcstd(path, objects=(), **kw):
    return {"kind": "fcstd", "path": path, "objects": list(objects), "tol": TOL, **kw}


def _mm(x):
    return f"{x:g} mm"


def _plate(rng, pad=True, hole=False):
    L = rng.randint(30, 120)
    W = rng.randint(15, min(L, 80))
    T = pick(rng, [2, 3, 4, 5, 6, 8, 10, 12])
    p = {"L": L, "W": W, "T": T, "pad": pad}
    if hole:
        hl, hw = rng.randint(4, max(5, L // 3)), rng.randint(4, max(5, W // 3))
        x0, y0 = rng.randint(2, L - hl - 2), rng.randint(2, W - hw - 2)
        p["hole"] = [x0, y0, x0 + hl, y0 + hw]
    return p


def _doc(rng):
    d = pick(rng, DIRS)
    stem = f"{pick(rng, PARTS)}_{rng.randint(10, 99)}"
    return d, stem, f"{d}/{stem}.FCStd"


def _plate_objs(p, length=None, cons=None, recomputed=False):
    """The Body, Sketch and Pad as the plate model has them (with optional new values)."""
    pad = {"select": {"name": "Pad", "in": "Body"}, "type": "PartDesign::Pad",
           "props": {"Length": p["T"] if length is None else length, "Profile": "Sketch", "Reversed": False}}
    sk = {"select": {"name": "Sketch", "in": "Body"}, "type": "Sketcher::SketchObject",
          "constraints": {"length": p["L"], "width": p["W"], **(cons or {})}}
    if recomputed:
        pad["recomputed"] = sk["recomputed"] = True
    body = {"select": {"name": "Body"}, "type": "PartDesign::Body", "props": {"Group": ["Sketch", "Pad"], "Tip": "Pad"}}
    return [body, sk, pad]


def _new(rng, old, lo, hi):
    while True:
        v = rng.randint(lo, hi)
        if abs(v - old) >= 2:
            return v


def _say(rng, templates, path, **kw):
    return phrase(rng, templates, f=tilde(path), **kw)


SAVE = " Save the file (Ctrl+S) in place, as .FCStd."


# ------------------------------------------------------------------------------------------------ short

def save_as(rng, idx):
    d, stem, path = _doc(rng)
    p = _plate(rng)
    model = {"doc": stem, "path": path, "plate": p}
    new_stem = f"{stem}_{pick(rng, ['rev', 'v', 'copy', 'final', 'release'])}{rng.randint(2, 9)}"
    new = f"{d}/{new_stem}.FCStd"
    other = f"{DIRS[1] if d == DIRS[0] else DIRS[0]}/{new_stem}.FCStd"
    instr = _say(rng, [
        "In FreeCAD, the part {f} is open. Save a copy of it as {n} in the same folder (File > Save As), as a FreeCAD .FCStd file. Keep {f} as it is.",
        "Use File > Save As to store the open model {f} under the name {n}, next to the original. The original file stays.",
        "Save the FreeCAD document {f} under a new name: {n}, same folder, .FCStd format."],
        path, n=new.rsplit("/", 1)[1])
    check = _check({"kind": "all", "checks": [_fcstd(new, _plate_objs(p)), _fcstd(path, _plate_objs(p))]})
    nm = [("other_folder", fc(path, f"doc.saveAs({other!r})")),
          ("other_name", fc(path, f"doc.saveAs({(d + '/' + new_stem + '_1.FCStd')!r})")),
          ("original_moved", fc(path, f"doc.saveAs({new!r})") + [
              {"type": "execute", "command": ["rm", "-f", path], "shell": False}]),
          ("step_instead", fc(path, f"import Import\nImport.export([o('Body')], {new[:-6] + '.step'!r})"))]
    return _spec("cad_save_as", instr, model, check, fc(path, f"doc.saveAs({new!r})"), nm,
                 {"new": new}, SHORT, extra_allow=[new, other] + _allow(new)[1:])


BOX_LABELS = ["Housing", "Lid", "Spacer", "Base", "Riser", "Block", "Stop", "Pad_Block", "Rail", "Cap"]
DIMS = {"Length": "length (X)", "Width": "width (Y)", "Height": "height (Z)"}


def _boxes(rng, n):
    labels = rng.sample(BOX_LABELS, n)
    out, x = [], 0
    for i, lab in enumerate(labels):
        b = {"name": "Box" if i == 0 else f"Box{i:03d}", "label": lab, "L": rng.randint(10, 60),
             "W": rng.randint(10, 60), "H": rng.randint(5, 40), "pos": [x, 0, 0]}
        x += b["L"] + rng.randint(5, 20)
        out.append(b)
    return out


def _box_objs(boxes, changed=None):
    out = []
    for b in boxes:
        props = {"Length": b["L"], "Width": b["W"], "Height": b["H"], "Label": b["label"],
                 "Placement": {"position": b["pos"]}}
        if changed and changed[0] == b["name"]:
            props[changed[1]] = changed[2]
        out.append({"select": {"name": b["name"]}, "type": "Part::Box", "props": props})
    return out


def box_dim(rng, idx):
    d, stem, path = _doc(rng)
    boxes = _boxes(rng, rng.randint(2, 3))
    model = {"doc": stem, "path": path, "boxes": boxes}
    k = rng.randrange(len(boxes))
    b = boxes[k]
    dim = pick(rng, list(DIMS))
    old = b[{"Length": "L", "Width": "W", "Height": "H"}[dim]]
    new = _new(rng, old, 5, 80)
    other_dim = pick(rng, [x for x in DIMS if x != dim])
    other_box = boxes[(k + 1) % len(boxes)]
    instr = _say(rng, [
        "In FreeCAD, the model {f} is open. Select the box labelled \"{lab}\" and set its {dw} to {v}.",
        "Change the {dn} of the Part box \"{lab}\" in {f} from {o} to {v} (Data tab of its properties).",
        "The box \"{lab}\" in {f} must have a {dn} of {v}. Edit it; leave the other boxes as they are."],
        path, lab=b["label"], dw=DIMS[dim], dn=dim, v=_mm(new), o=_mm(old)) + SAVE
    check = _check(_fcstd(path, _box_objs(boxes, (b["name"], dim, new))))
    ok = f"o({b['name']!r}).{dim} = {new}\ndoc.recompute()\ndoc.save()"
    nm = [("off_by_one", fc(path, f"o({b['name']!r}).{dim} = {new + 1}\ndoc.recompute()\ndoc.save()")),
          ("wrong_dimension", fc(path, f"o({b['name']!r}).{other_dim} = {new}\ndoc.recompute()\ndoc.save()")),
          ("wrong_box", fc(path, f"o({other_box['name']!r}).{dim} = {new}\ndoc.recompute()\ndoc.save()")),
          ("saved_under_other_name", fc(path, ok.replace("doc.save()", f"doc.saveAs({path[:-6] + '_1.FCStd'!r})")))]
    return _spec("cad_box_dim", instr, model, check, fc(path, ok), nm,
                 {"box": b["name"], "dim": dim, "old": old, "new": new}, SHORT, extra_allow=[path[:-6] + "_1.FCStd"])


def pad_length(rng, idx):
    d, stem, path = _doc(rng)
    p = _plate(rng)
    model = {"doc": stem, "path": path, "plate": p}
    new = _new(rng, p["T"], 2, 30)
    instr = _say(rng, [
        "In FreeCAD, the part {f} is open. Set the Length of the feature Pad (in Body) to {v}.",
        "Make the plate in {f} {v} thick: change the Pad's Length from {o} to {v}.",
        "Edit the Pad of {f} (double-click it in the model tree, or its Length in the Data tab) so it is {v} long."],
        path, v=_mm(new), o=_mm(p["T"])) + SAVE
    check = _check(_fcstd(path, _plate_objs(p, length=new)))
    ok = f"o('Pad').Length = {new}\ndoc.recompute()\ndoc.save()"
    nm = [("off_by_one", fc(path, ok.replace(f"= {new}\n", f"= {new + 1}\n"))),
          ("sketch_changed_instead", fc(path, f"o('Sketch').setDatum('width', App.Units.Quantity('{new} mm'))\ndoc.recompute()\ndoc.save()")),
          ("reversed", fc(path, f"o('Pad').Length = {new}\no('Pad').Reversed = True\ndoc.recompute()\ndoc.save()")),
          ("saved_under_other_name", fc(path, ok.replace("doc.save()", f"doc.saveAs({path[:-6] + '_1.FCStd'!r})")))]
    return _spec("cad_pad_length", instr, model, check, fc(path, ok), nm, {"new": new}, SHORT,
                 extra_allow=[path[:-6] + "_1.FCStd"])


RENAMES = {"Pad": ["BasePlate", "Plate", "Body_Extrude", "MainPad", "Blank"],
           "Sketch": ["Outline", "Profile", "BaseSketch", "Footprint"],
           "Body": ["Part_Body", "Bracket_Body", "MainBody", "Workpiece"]}


def rename(rng, idx):
    d, stem, path = _doc(rng)
    p = _plate(rng)
    model = {"doc": stem, "path": path, "plate": p}
    target = pick(rng, sorted(RENAMES))
    new = f"{pick(rng, RENAMES[target])}_{rng.randint(1, 9)}"
    other = pick(rng, [x for x in sorted(RENAMES) if x != target])
    want = _plate_objs(p)
    for o in want:
        o["props"] = {**o.get("props", {}), "Label": new if o["select"]["name"] == target else o["select"]["name"]}
    instr = _say(rng, [
        "In FreeCAD, rename the feature {t} of {f} to \"{n}\" (select it in the model tree and press F2).",
        "Give the object labelled {t} in {f} the new label {n} (exact spelling).",
        "The {t} in the model tree of {f} should be called {n}. Rename it."], path, t=target, n=new) + SAVE
    check = _check(_fcstd(path, want))
    nm = [("wrong_object", fc(path, f"o({other!r}).Label = {new!r}\ndoc.save()")),
          ("wrong_case", fc(path, f"o({target!r}).Label = {new.lower()!r}\ndoc.save()")),
          ("saved_under_other_name", fc(path, f"o({target!r}).Label = {new!r}\ndoc.saveAs({path[:-6] + '_1.FCStd'!r})"))]
    return _spec("cad_rename", instr, model, check, fc(path, f"o({target!r}).Label = {new!r}\ndoc.save()"), nm,
                 {"target": target, "new": new}, SHORT, extra_allow=[path[:-6] + "_1.FCStd"])


# ------------------------------------------------------------------------------------------------ medium

def sketch_dim(rng, idx):
    d, stem, path = _doc(rng)
    p = _plate(rng)
    model = {"doc": stem, "path": path, "plate": p}
    which = pick(rng, ["length", "width"])
    old = p["L"] if which == "length" else p["W"]
    new = _new(rng, old, 15, 140)
    other = "width" if which == "length" else "length"
    instr = _say(rng, [
        "In FreeCAD, open the Sketch of {f} and change its dimension constraint named \"{c}\" from {o} to {v}. Close the sketch, recompute (Ctrl+R) and save (Ctrl+S).",
        "The plate in {f} must be {v} in its {c}: edit the Sketch's constraint \"{c}\" (it is {o} now), leave the sketch, recompute and save the file.",
        "Change the sketch constraint {c} of {f} to {v} so the pad follows; recompute and save in place."],
        path, c=which, o=_mm(old), v=_mm(new))
    check = _check(_fcstd(path, _plate_objs(p, cons={which: new}, recomputed=True)))
    ok = f"o('Sketch').setDatum({which!r}, App.Units.Quantity('{new} mm'))\ndoc.recompute()\ndoc.save()"
    nm = [("other_constraint", fc(path, ok.replace(repr(which), repr(other)))),
          ("off_by_one", fc(path, ok.replace(f"'{new} mm'", f"'{new + 1} mm'"))),
          ("pad_changed_instead", fc(path, f"o('Pad').Length = {new}\ndoc.recompute()\ndoc.save()")),
          ("not_recomputed", fc(path, ok.replace("doc.recompute()\n", "")))]
    return _spec("cad_sketch_dim", instr, model, check, fc(path, ok), nm, {"constraint": which, "old": old, "new": new},
                 MEDIUM)


def add_pad(rng, idx):
    d, stem, path = _doc(rng)
    p = _plate(rng, pad=False)
    model = {"doc": stem, "path": path, "plate": p}
    length = p["T"]
    want = [{"select": {"name": "Body"}, "type": "PartDesign::Body"},
            {"select": {"type": "PartDesign::Pad", "in": "Body"}, "recomputed": True,
             "props": {"Length": length, "Profile": "Sketch", "Reversed": False, "Midplane": False}},
            {"select": {"name": "Sketch", "in": "Body"}, "constraints": {"length": p["L"], "width": p["W"]}}]
    instr = _say(rng, [
        "In FreeCAD (Part Design), {f} has a Body with a closed Sketch and no solid yet. Make a Pad from Sketch with a length of {v}, in the normal direction (not reversed, not symmetric).",
        "Pad the sketch \"Sketch\" in the Body of {f} by {v} (Part Design > Pad, Length {v}).",
        "Turn the rectangle Sketch of {f} into a solid: a Part Design Pad of {v}, default direction."],
        path, v=_mm(length)) + SAVE
    check = _check(_fcstd(path, want, absent_types=["Part::Extrusion"]))
    mk = ("b = o('Body')\npad = b.newObject('PartDesign::Pad', 'Pad')\npad.Profile = o('Sketch')\n"
          "pad.Length = {L}\n{extra}doc.recompute()\ndoc.save()")
    nm = [("wrong_length", fc(path, mk.format(L=length + 1, extra=""))),
          ("reversed", fc(path, mk.format(L=length, extra="pad.Reversed = True\n"))),
          ("symmetric", fc(path, mk.format(L=length, extra="pad.Midplane = True\n"))),
          ("part_extrude_instead", fc(path, "e = doc.addObject('Part::Extrusion', 'Extrude')\ne.Base = o('Sketch')\n"
                                             f"e.DirMode = 'Normal'\ne.LengthFwd = {length}\ne.Solid = True\ndoc.recompute()\ndoc.save()"))]
    return _spec("cad_add_pad", instr, model, check, fc(path, mk.format(L=length, extra="")), nm,
                 {"length": length}, MEDIUM)


def add_pocket(rng, idx):
    d, stem, path = _doc(rng)
    p = _plate(rng, hole=True)
    model = {"doc": stem, "path": path, "plate": p}
    depth = pick(rng, [x for x in range(1, p["T"]) if x != p["T"]] or [1])
    want = [{"select": {"name": "Body"}, "props": {"Group": ["Sketch", "Pad", "Sketch001", "Pocket"], "Tip": "Pocket"}},
            {"select": {"type": "PartDesign::Pocket", "in": "Body"}, "recomputed": True,
             "props": {"Length": depth, "Profile": "Sketch001", "Type": 0, "Reversed": False, "Midplane": False}},
            {"select": {"name": "Pad"}, "props": {"Length": p["T"]}}]
    instr = _say(rng, [
        "In FreeCAD (Part Design), {f} has a padded plate and a second sketch, Sketch001, on its top face. Make a Pocket from Sketch001 with a depth (Length) of {v}, type Dimension.",
        "Cut the rectangle Sketch001 of {f} into the plate: a Part Design Pocket, Length {v}, default direction.",
        "Use Sketch001 of {f} for a Pocket {v} deep (type Dimension, not Through all)."],
        path, v=_mm(depth)) + SAVE
    check = _check(_fcstd(path, want))
    mk = ("b = o('Body')\npk = b.newObject('PartDesign::{t}', 'Pocket')\npk.Profile = o('Sketch001')\n"
          "pk.Length = {L}\n{extra}doc.recompute()\ndoc.save()")
    nm = [("wrong_depth", fc(path, mk.format(t="Pocket", L=depth + 1, extra=""))),
          ("through_all", fc(path, mk.format(t="Pocket", L=depth, extra="pk.Type = 'ThroughAll'\n"))),
          ("pad_instead", fc(path, mk.format(t="Pad", L=depth, extra=""))),
          ("not_recomputed", fc(path, mk.format(t="Pocket", L=depth, extra="").replace("doc.recompute()\n", "")))]
    return _spec("cad_add_pocket", instr, model, check, fc(path, mk.format(t="Pocket", L=depth, extra="")), nm,
                 {"depth": depth}, MEDIUM)


ALIASES = ["plate_len", "thickness", "pad_len", "t_plate", "depth"]


def sheet_param(rng, idx):
    d, stem, path = _doc(rng)
    p = _plate(rng)
    alias = pick(rng, ALIASES)
    w_alias = "width_ref"
    model = {"doc": stem, "path": path, "plate": p,
             "sheet": {"B1": [alias, p["T"], alias], "B2": [w_alias, p["W"], w_alias]}}
    new = _new(rng, p["T"], 2, 30)
    objs = _plate_objs(p, length=new, recomputed=True)
    objs[2]["expressions"] = {"Length": alias}
    want = objs + [{"select": {"name": "Params"}, "type": "Spreadsheet::Sheet"}]
    cells = {"Params": {"B1": {"value": new, "alias": alias}, "B2": {"value": p["W"], "alias": w_alias}}}
    instr = _say(rng, [
        "In FreeCAD, the Pad of {f} takes its length from the spreadsheet Params (cell B1, alias {a}). Change B1 to {v}, recompute (Ctrl+R) so the pad follows, and save (Ctrl+S).",
        "Make the plate in {f} {v} mm thick through its parameter table: edit cell B1 ({a}) of the spreadsheet Params, then recompute and save. Do not edit the Pad directly.",
        "Open the spreadsheet Params of {f}, set the value of {a} (cell B1) to {v}, recompute the model and save it in place."],
        path, a=alias, v=new)
    check = _check(_fcstd(path, want, cells=cells))
    ok = f"o('Params').set('B1', '{new}')\ndoc.recompute()\ndoc.save()"
    nm = [("pad_set_directly", fc(path, f"o('Pad').setExpression('Length', None)\no('Pad').Length = {new}\ndoc.recompute()\ndoc.save()")),
          ("wrong_cell", fc(path, ok.replace("'B1'", "'B2'"))),
          ("off_by_one", fc(path, ok.replace(f"'{new}'", f"'{new + 1}'"))),
          ("not_recomputed", fc(path, ok.replace("doc.recompute()\n", "")))]
    return _spec("cad_sheet_param", instr, model, check, fc(path, ok), nm, {"alias": alias, "new": new}, MEDIUM)


def export_step(rng, idx):
    d, stem, path = _doc(rng)
    p = _plate(rng)
    box = {"name": "Box", "label": pick(rng, BOX_LABELS), "L": rng.randint(10, 40), "W": rng.randint(10, 40),
           "H": rng.randint(5, 30), "pos": [p["L"] + rng.randint(10, 40), 0, 0]}
    model = {"doc": stem, "path": path, "plate": p, "boxes": [box]}
    out_dir = pick(rng, DIRS)
    out = f"{out_dir}/{stem}{pick(rng, ['', '_export', '_step', '_cam'])}.step"
    other_dir = DIRS[1] if out_dir == DIRS[0] else DIRS[0]
    instr = _say(rng, [
        "In FreeCAD, export the Body of {f} (only the Body, not the box \"{b}\") as a STEP file {o} (File > Export, type STEP with colors *.step *.stp).",
        "Select the Body in the model tree of {f} and export it to {o} in STEP format. Do not include \"{b}\".",
        "Make a STEP export of the part body in {f}: just the Body, saved as {o}."],
        path, b=box["label"], o=tilde(out))
    check = _check({"kind": "step", "path": out, "solids": 1, "bbox": [0, 0, 0, p["L"], p["W"], p["T"]], "tol": 1e-3})
    exp = "import Import\nImport.export([{objs}], {out!r})"
    nm = [("wrong_object", fc(path, exp.format(objs="o('Box')", out=out))),
          ("both_objects", fc(path, exp.format(objs="o('Body'), o('Box')", out=out))),
          ("wrong_folder", fc(path, exp.format(objs="o('Body')", out=f"{other_dir}/{out.rsplit('/', 1)[1]}"))),
          ("stl_named_step", fc(path, f"import Mesh\nMesh.export([o('Body')], '/tmp/drums-cad/x.stl')\n"
                                      f"import shutil\nshutil.copy('/tmp/drums-cad/x.stl', {out!r})"))]
    return _spec("cad_export_step", instr, model, check, fc(path, exp.format(objs="o('Body')", out=out)), nm,
                 {"out": out, "box": box}, MEDIUM, extra_allow=[out, f"{other_dir}/{out.rsplit('/', 1)[1]}"])


FAMILIES = {"cad_save_as": (save_as, 24), "cad_box_dim": (box_dim, 24), "cad_pad_length": (pad_length, 24),
            "cad_rename": (rename, 24), "cad_sketch_dim": (sketch_dim, 24), "cad_add_pad": (add_pad, 24),
            "cad_add_pocket": (add_pocket, 24), "cad_sheet_param": (sheet_param, 24),
            "cad_export_step": (export_step, 24)}
