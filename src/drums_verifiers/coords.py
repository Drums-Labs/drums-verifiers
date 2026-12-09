"""The coordinate shape adapter: a GUI tool call whose coordinates come in another shape is rewritten to the tools' x, y.

Base Qwen3.5 (Qwen3-VL convention) answers `computer_click {"x": [125, 965], "clicks": 2}`: the point as a pair in x.
The tools take integers x and y, so such a call is refused before it runs. `adapt_args` rewrites the parsed arguments
before validation, for click, move, scroll and drag; the first shape that applies wins, and each change has a reason:

    x_pair          x is [x, y] and y is absent                         (drag: x1 and x2 pairs, y1 and y2 absent)
    x_string_pair   x is the string "x, y" (or "(x, y)") and y is absent or equal to its second number; a y that
                    disagrees is left alone (click, move, scroll; Qwen3.5 4B and 9B, certification 2026-12-09)
    coordinate_key  coordinate (or coordinates) is [x, y], x and y absent; the key is removed
                    (drag: start_coordinate + end_coordinate (or coordinate) pairs)
    rounded         a coordinate was a float with a fraction (Python's round()); a whole float becomes an int silently

The same rules run in the Drums eval worker; keep the two identical. This module is embedded verbatim into the chat
program (drums_chat/__init__.py), so it uses no imports at all.
"""


ADAPTED_TOOLS = {"click": ("x", "y", "button", "clicks"), "move": ("x", "y"), "scroll": ("x", "y", "amount"),
                 "drag": ("x1", "y1", "x2", "y2")}
"""The tools the adapter touches, with their parameters in schema order (the order of the rewritten arguments)."""
ADAPTED_META = "drums_adapted"
"""The MCP request _meta key the chat program sends an adapted call's reasons in (tools.py puts them in the transcript)."""


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num_text(t):
    """"717" or "-10.6" -> the number; anything else (also "1e3", "inf") -> None. The eval worker's regex, without re."""
    body = t[1:] if t.startswith("-") else t
    whole, dot, frac = body.partition(".")
    if not whole.isdigit() or not whole.isascii() or (dot and (not frac.isdigit() or not frac.isascii())):
        return None
    return float(t) if dot else int(t)


def _string_pair(v):
    """"717, 683" or "(717, 683)" or "[717, 683]" -> [717, 683]; anything else -> None."""
    if not isinstance(v, str):
        return None
    t = v.strip()
    if t[:1] in "([" and t:
        t = t[1:]
    if t[-1:] in ")]" and t:
        t = t[:-1]
    parts = t.split(",")
    if len(parts) != 2:
        return None
    nums = [_num_text(p.strip()) for p in parts]
    return nums if all(n is not None for n in nums) else None


def _pair(v):
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_num(n) for n in v):
        return list(v)
    return None


def adapt_args(tool: str, args: dict) -> tuple[dict, list[str]]:
    """(arguments in the tool's shape, reasons). No reasons: nothing changed and the caller keeps the original call."""
    order = ADAPTED_TOOLS.get(tool)
    if order is None or not isinstance(args, dict):
        return args, []
    a, reasons = dict(args), []
    if tool == "drag":
        p1, p2 = _pair(a.get("x1")), _pair(a.get("x2"))
        start, end = _pair(a.get("start_coordinate")), _pair(a.get("end_coordinate", a.get("coordinate")))
        if p1 and p2 and "y1" not in a and "y2" not in a:
            (a["x1"], a["y1"]), (a["x2"], a["y2"]) = p1, p2
            reasons.append("x_pair")
        elif start and end and not any(k in a for k in ("x1", "y1", "x2", "y2")):
            for k in ("start_coordinate", "end_coordinate", "coordinate"):
                a.pop(k, None)
            (a["x1"], a["y1"]), (a["x2"], a["y2"]) = start, end
            reasons.append("coordinate_key")
        coords = ("x1", "y1", "x2", "y2")
    else:
        p = _pair(a.get("x"))
        key = "coordinate" if "coordinate" in a else "coordinates"
        c = _pair(a.get(key))
        sp = _string_pair(a.get("x"))
        if p and "y" not in a:
            a["x"], a["y"] = p
            reasons.append("x_pair")
        elif sp and ("y" not in a or (_is_num(a["y"]) and a["y"] == sp[1])):
            # Qwen3.5 4B and 9B (certification 2026-12-09): {"x": "717, 683", "y": 683} or {"x": "719, 679"}. Read only
            # when y is absent or agrees; a y that disagrees is ambiguous and is left for the tool to refuse.
            a["x"], a["y"] = sp
            reasons.append("x_string_pair")
        elif c and "x" not in a and "y" not in a:
            del a[key]
            a["x"], a["y"] = c
            reasons.append("coordinate_key")
        coords = ("x", "y")
    for k in coords:
        v = a.get(k)
        if isinstance(v, float) and v - v == 0:     # finite (inf and nan are left for the tool to refuse)
            if v != int(v) and "rounded" not in reasons:
                reasons.append("rounded")
            a[k] = int(round(v))
    if not reasons:
        return args, []
    return {**{k: a[k] for k in order if k in a}, **{k: v for k, v in a.items() if k not in order}}, reasons
