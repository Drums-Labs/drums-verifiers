"""drums_cad: the lab verifier for CAD tasks (FreeCAD). Install as root: /etc/drums/verifiers/drums_cad.py.

Same contract as drums_t6 (drumsd docs/custom-tasks.md):

    check(ctx, kind, **options)       the primary checker: ctx.read_file, ElementTree over the .FCStd's Document.xml,
                                      a regex tokenizer over a STEP file
    check_alt(ctx, kind, **options)   an independent second checker: the file read through the desktop's own python3
                                      (ctx.run), Document.xml parsed by a streaming expat parser, the STEP file split
                                      into entity records by a hand-written scanner

Both return {"score": 0.0 or 1.0, "info": {...}}. A state the agent can reach never raises: a missing, unreadable or
malformed file scores 0 with the reason. Standard library only. Never pixels: the checks read the saved model.

Kinds:
  fcstd   path; objects: [{select, type?, props?, expressions?, count?}]; absent_types: [type]; cells: {sheet: {ref:
          {value?, alias?}}}; tol. `select` is {"name": N} | {"label": L} | {"type": T}, optionally with "in": BODY
          (the object is in that Body's Group); `count` (default 1) is how many objects must match. props compare a
          number within tol, a string, a link (object name), a link list (names, in order), or {"position": [x,y,z]}
          (a Placement's base). expressions: {property: text the expression must contain}.
  step    path; solids: the number of MANIFOLD_SOLID_BREP entities; bbox: [xmin, ymin, zmin, xmax, ymax, zmax] of the
          vertices (VERTEX_POINT), within tol.
  all     checks: [sub-options]; every one must pass.
"""
import base64
import io
import math
import re
import zipfile

VERSION = 1


def _ok(score, **info):
    return {"score": 1.0 if score else 0.0, "info": info}


def _read(ctx, path):
    return ctx.read_file(path)


def _read_alt(ctx, path):
    """The desktop's own python3 through the guest's execute route (a different route from /file)."""
    r = ctx.run(["python3", "-I", "-c",
                 "import base64,sys\ntry:\n d=open(sys.argv[1],'rb').read()\nexcept FileNotFoundError:\n print('T6-ABSENT');sys.exit(0)\n"
                 "except IsADirectoryError:\n print('T6-DIR');sys.exit(0)\nprint(base64.b64encode(d).decode())", path], timeout=60)
    if r.get("returncode") != 0:
        raise RuntimeError(f"read through execute failed: rc {r.get('returncode')}: {(r.get('error') or '')[:200]}")
    out = (r.get("output") or "").strip()
    if out in ("T6-ABSENT", "T6-DIR"):
        return None
    return base64.b64decode(out)


def _num(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if s.startswith("="):
        s = s[1:].strip()
    s = re.sub(r"\s*mm$", "", s)
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------------------------------------ the model
# Both parsers return the same shape:
#   {"objects": [(name, type, flags)], "props": {name: {prop: value}}, "expr": {name: {path: text}},
#    "cells": {name: {ref: (content, alias)}}}
# A property value is a float (Float, Integer, Length, Distance, Angle, Percent, Bool as 0/1), a str (String,
# Enumeration index is not used), ("link", name), ("links", [names]) or ("placement", (x, y, z)).

def _document_xml(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    return z.read("Document.xml")


def _value_et(prop):
    for ch in prop:
        tag = ch.tag
        if tag in ("Float", "Integer", "Bool", "String", "Uuid"):
            v = ch.get("value")
            if tag == "Bool":
                return 1.0 if v == "true" else 0.0
            if tag in ("Float", "Integer"):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
            return v
        if tag in ("Link", "LinkSub"):
            return ("link", ch.get("value") or "")
        if tag in ("LinkList", "LinkSubList"):
            return ("links", [x.get("value") or x.get("obj") or "" for x in ch if x.tag in ("Link", "LinkSub")])
        if tag == "PropertyPlacement":
            try:
                return ("placement", tuple(float(ch.get(k)) for k in ("Px", "Py", "Pz")))
            except (TypeError, ValueError):
                return None
    return None


def _model_et(xml):
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    objects, props, expr, cells, cons = [], {}, {}, {}, {}
    objs = root.find("Objects")
    for o in ([] if objs is None else objs.findall("Object")):
        objects.append((o.get("name"), o.get("type"), {k: o.get(k) for k in ("Touched", "Invalid") if o.get(k)}))
    data = root.find("ObjectData")
    for o in ([] if data is None else data.findall("Object")):
        name = o.get("name")
        pp, ee, cc, kk = {}, {}, {}, {}
        ps = o.find("Properties")
        for p in ([] if ps is None else ps.findall("Property")):
            pname = p.get("name")
            if pname == "ExpressionEngine":
                for e in p.iter("Expression"):
                    ee[e.get("path")] = e.get("expression") or ""
                continue
            if pname == "cells":
                for c in p.iter("Cell"):
                    cc[c.get("address")] = (c.get("content") or "", c.get("alias") or "")
                continue
            if pname == "Constraints":
                for c in p.iter("Constrain"):
                    if c.get("Name"):
                        try:
                            kk[c.get("Name")] = float(c.get("Value"))
                        except (TypeError, ValueError):
                            pass
                continue
            pp[pname] = _value_et(p)
        props[name], expr[name], cells[name], cons[name] = pp, ee, cc, kk
    return {"objects": objects, "props": props, "expr": expr, "cells": cells, "constraints": cons}


def _model_sax(doc):
    """The same model from a streaming expat parser (no ElementTree)."""
    from xml.parsers import expat
    m = {"objects": [], "props": {}, "expr": {}, "cells": {}, "constraints": {}}
    st = {"section": None, "obj": None, "prop": None, "list": None, "done": False}

    def start(tag, a):
        sec = st["section"]
        if tag in ("Objects", "ObjectData"):
            st["section"] = tag
        elif tag == "Object" and sec == "Objects":
            m["objects"].append((a.get("name"), a.get("type"), {k: a[k] for k in ("Touched", "Invalid") if a.get(k)}))
        elif tag == "Object" and sec == "ObjectData":
            st["obj"] = a.get("name")
            for k in ("props", "expr", "cells", "constraints"):
                m[k].setdefault(st["obj"], {})
        elif st["obj"] is None:
            return
        elif tag == "Property":
            st["prop"], st["done"], st["list"] = a.get("name"), False, None
        elif tag == "Expression":
            m["expr"][st["obj"]][a.get("path")] = a.get("expression") or ""
        elif tag == "Cell":
            m["cells"][st["obj"]][a.get("address")] = (a.get("content") or "", a.get("alias") or "")
        elif tag == "Constrain":
            if a.get("Name"):
                try:
                    m["constraints"][st["obj"]][a["Name"]] = float(a.get("Value"))
                except (TypeError, ValueError):
                    pass
        elif st["prop"] in ("ExpressionEngine", "cells", "Constraints") or st["done"]:
            return
        elif st["list"] is not None:
            if tag in ("Link", "LinkSub"):
                st["list"].append(a.get("value") or a.get("obj") or "")
        elif tag in ("LinkList", "LinkSubList"):
            st["list"] = []
            m["props"][st["obj"]][st["prop"]] = ("links", st["list"])
        elif tag in ("Float", "Integer"):
            try:
                m["props"][st["obj"]][st["prop"]] = float(a.get("value"))
            except (TypeError, ValueError):
                m["props"][st["obj"]][st["prop"]] = None
            st["done"] = True
        elif tag == "Bool":
            m["props"][st["obj"]][st["prop"]] = 1.0 if a.get("value") == "true" else 0.0
            st["done"] = True
        elif tag in ("String", "Uuid"):
            m["props"][st["obj"]][st["prop"]] = a.get("value")
            st["done"] = True
        elif tag in ("Link", "LinkSub"):
            m["props"][st["obj"]][st["prop"]] = ("link", a.get("value") or "")
            st["done"] = True
        elif tag == "PropertyPlacement":
            try:
                m["props"][st["obj"]][st["prop"]] = ("placement", tuple(float(a.get(k)) for k in ("Px", "Py", "Pz")))
            except (TypeError, ValueError):
                m["props"][st["obj"]][st["prop"]] = None
            st["done"] = True

    def end(tag):
        if tag in ("Objects", "ObjectData"):
            st["section"] = None
        elif tag == "Object" and st["section"] == "ObjectData":
            st["obj"] = None
        elif tag == "Property":
            st["prop"], st["list"], st["done"] = None, None, False
        elif tag in ("LinkList", "LinkSubList"):
            st["list"] = None
            st["done"] = True

    p = expat.ParserCreate()
    p.StartElementHandler, p.EndElementHandler = start, end
    p.Parse(doc, True)
    return m


# ------------------------------------------------------------------------------------------------ comparisons

def _match(want, got, tol):
    if isinstance(want, bool):
        return got == (1.0 if want else 0.0)
    if isinstance(want, (int, float)):
        g = got if isinstance(got, float) else None
        return g is not None and abs(g - float(want)) <= tol
    if isinstance(want, str):
        if isinstance(got, tuple) and got[0] == "link":
            return got[1] == want
        return isinstance(got, str) and got == want
    if isinstance(want, list):
        return isinstance(got, tuple) and got[0] == "links" and list(got[1]) == want
    if isinstance(want, dict) and "position" in want:
        return (isinstance(got, tuple) and got[0] == "placement"
                and all(abs(a - float(b)) <= tol for a, b in zip(got[1], want["position"])))
    return False


def _members(m, body):
    g = (m["props"].get(body) or {}).get("Group")
    return list(g[1]) if isinstance(g, tuple) and g[0] == "links" else None


def _select(m, sel):
    types = {n: t for n, t, _ in m["objects"]}
    names = [n for n, _, _ in m["objects"]]
    if "in" in sel:
        mem = _members(m, sel["in"])
        names = [n for n in names if mem is not None and n in mem]
    if "name" in sel:
        names = [n for n in names if n == sel["name"]]
    if "label" in sel:
        names = [n for n in names if (m["props"].get(n) or {}).get("Label") == sel["label"]]
    if "type" in sel:
        names = [n for n in names if types.get(n) == sel["type"]]
    return names


def _judge(m, o):
    tol = float(o.get("tol", 1e-6))
    types = {n: t for n, t, _ in m["objects"]}
    for t in o.get("absent_types") or []:
        if t in types.values():
            return _ok(False, reason="type present", type=t)
    for spec in o.get("objects") or []:
        names = _select(m, spec["select"])
        want_n = spec.get("count", 1)
        if len(names) != want_n:
            return _ok(False, reason="selection count", select=spec["select"], got=len(names), want=want_n)
        for n in names:
            if "type" in spec and types.get(n) != spec["type"]:
                return _ok(False, reason="type differs", object=n, got=types.get(n))
            props = m["props"].get(n) or {}
            for k, v in (spec.get("props") or {}).items():
                if not _match(v, props.get(k), tol):
                    return _ok(False, reason="property differs", object=n, prop=k, got=str(props.get(k))[:80])
            for k, v in (spec.get("expressions") or {}).items():
                e = (m["expr"].get(n) or {}).get(k)
                if e is None or v not in e:
                    return _ok(False, reason="expression differs", object=n, prop=k, got=(e or "")[:80])
            for k, v in (spec.get("constraints") or {}).items():
                c = (m["constraints"].get(n) or {}).get(k)
                if c is None or abs(c - float(v)) > tol:
                    return _ok(False, reason="constraint differs", object=n, constraint=k, got=c)
            if spec.get("recomputed") and any(f for nn, _, f in m["objects"] if nn == n):
                return _ok(False, reason="not recomputed", object=n)
    for sheet, refs in (o.get("cells") or {}).items():
        cells = m["cells"].get(sheet)
        if cells is None:
            return _ok(False, reason="no such sheet", sheet=sheet)
        for ref, w in refs.items():
            content, alias = cells.get(ref, ("", ""))
            if "value" in w:
                v = _num(content)
                if v is None or abs(v - float(w["value"])) > tol:
                    return _ok(False, reason="cell differs", cell=ref, got=content[:40])
            if "alias" in w and alias != w["alias"]:
                return _ok(False, reason="alias differs", cell=ref, got=alias)
    return _ok(True, objects=len(m["objects"]))


def _fcstd(ctx, o, read, parse):
    data = read(ctx, o["path"])
    if data is None:
        return _ok(False, reason="missing", path=o["path"])
    try:
        m = parse(_document_xml(data))
    except Exception as e:  # noqa: BLE001 - any unreadable model is a 0
        return _ok(False, reason=f"unreadable: {type(e).__name__}")
    return _judge(m, o)


# ------------------------------------------------------------------------------------------------ STEP

_HEAD = re.compile(rb"\AISO-10303-21;\s*HEADER;.*?FILE_SCHEMA\s*\(.*?ENDSEC;\s*DATA;", re.S)


def _step_valid(data):
    return bool(_HEAD.match(data.lstrip(b"\xef\xbb\xbf").lstrip())) and b"END-ISO-10303-21;" in data[-4096:]


def _step_re(data):
    """-> (solids, vertex points) with regular expressions over the whole DATA section."""
    text = data.decode("latin-1")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    ents = {m.group(1): (m.group(2), m.group(3)) for m in
            re.finditer(r"#(\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*?)\)\s*;", text, re.S)}
    solids = sum(1 for k, _ in ents.values() if k == "MANIFOLD_SOLID_BREP")
    pts = []
    for k, args in ents.values():
        if k == "VERTEX_POINT":
            ref = re.findall(r"#(\d+)", args)
            p = ents.get(ref[-1]) if ref else None
            if p and p[0] == "CARTESIAN_POINT":
                nums = re.search(r"\(([^()]*)\)\s*$", p[1].strip())
                xyz = [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", nums.group(1) if nums else "")]
                if len(xyz) == 3:
                    pts.append(tuple(xyz))
    return solids, pts


def _step_scan(data):
    """-> (solids, vertex points) with a character scanner that splits the DATA section into records."""
    text = data.decode("latin-1")
    i = text.find("DATA;")
    body = text[i + 5:] if i >= 0 else ""
    recs, cur, quote, depth = [], [], False, 0
    j = 0
    while j < len(body):
        ch = body[j]
        if not quote and body.startswith("/*", j):
            k = body.find("*/", j + 2)
            j = len(body) if k < 0 else k + 2
            continue
        if ch == "'":
            quote = not quote
        if not quote:
            depth += ch == "("
            depth -= ch == ")"
        if ch == ";" and not quote and depth == 0:
            recs.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        j += 1
    ents = {}
    for r in recs:
        if not r.startswith("#") or "=" not in r:
            continue
        lhs, rhs = r.split("=", 1)
        rhs = rhs.strip()
        p = rhs.find("(")
        if p < 0:
            continue
        ents[lhs.strip()[1:]] = (rhs[:p].strip(), rhs[p + 1:rhs.rfind(")")])
    solids = [k for k, _ in ents.values()].count("MANIFOLD_SOLID_BREP")
    pts = []
    for k, args in ents.values():
        if k != "VERTEX_POINT":
            continue
        ref = args.split(",")[-1].strip().lstrip("#")
        p = ents.get(ref)
        if not p or p[0] != "CARTESIAN_POINT":
            continue
        inner = p[1][p[1].find("(", p[1].find(",")) + 1:p[1].rfind(")")]
        try:
            xyz = tuple(float(x) for x in inner.split(","))
        except ValueError:
            continue
        if len(xyz) == 3:
            pts.append(xyz)
    return solids, pts


def _step(ctx, o, read, parse):
    data = read(ctx, o["path"])
    if data is None:
        return _ok(False, reason="missing", path=o["path"])
    if not _step_valid(data):
        return _ok(False, reason="not an ISO-10303-21 file")
    try:
        solids, pts = parse(data)
    except Exception as e:  # noqa: BLE001
        return _ok(False, reason=f"unreadable: {type(e).__name__}")
    if "solids" in o and solids != o["solids"]:
        return _ok(False, reason="solid count", got=solids)
    if "bbox" in o:
        if not pts:
            return _ok(False, reason="no vertices")
        got = [min(p[i] for p in pts) for i in range(3)] + [max(p[i] for p in pts) for i in range(3)]
        tol = float(o.get("tol", 1e-3))
        if any(abs(a - float(b)) > tol for a, b in zip(got, o["bbox"])):
            return _ok(False, reason="bounding box", got=[round(x, 4) for x in got])
    return _ok(True, solids=solids)


# ------------------------------------------------------------------------------------------------ entry points

def _all(ctx, o, alt):
    for sub in o["checks"]:
        r = (check_alt if alt else check)(ctx, **sub)
        if r["score"] != 1.0:
            return {"score": 0.0, "info": {"failed": sub["kind"], "sub": r["info"]}}
    return {"score": 1.0, "info": {"subs": len(o["checks"])}}


def check(ctx, kind, **o):
    o["kind"] = kind
    if kind == "fcstd":
        return _fcstd(ctx, o, _read, _model_et)
    if kind == "step":
        return _step(ctx, o, _read, _step_re)
    if kind == "all":
        return _all(ctx, o, False)
    raise ValueError(f"unknown kind {kind!r}")


def check_alt(ctx, kind, **o):
    o["kind"] = kind
    if kind == "fcstd":
        return _fcstd(ctx, o, _read_alt, _model_sax)
    if kind == "step":
        return _step(ctx, o, _read_alt, _step_scan)
    if kind == "all":
        return _all(ctx, o, True)
    raise ValueError(f"unknown kind {kind!r}")
