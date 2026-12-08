"""The coordinate shape adapter: a GUI tool call whose coordinates come in another shape is rewritten to the tools' x, y.

Base Qwen3.5 (Qwen3-VL convention) answers `computer_click {"x": [125, 965], "clicks": 2}`: the point as a pair in x.
The tools take integers x and y, so such a call is refused before it runs. `adapt_args` rewrites the parsed arguments
before validation, for click, move, scroll and drag; the first shape that applies wins, and each change has a reason:

    x_pair          x is [x, y] and y is absent                         (drag: x1 and x2 pairs, y1 and y2 absent)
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
        if p and "y" not in a:
            a["x"], a["y"] = p
            reasons.append("x_pair")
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
