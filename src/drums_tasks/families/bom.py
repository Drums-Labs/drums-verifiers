"""Bills of materials (LibreOffice Calc): short edits and costing on a parts list, saved in place as .xlsx.

The workbook has a "BOM" sheet (Part No, Description, Qty, Unit Cost, and for some families Line Total) with 6 to 10
parts. The families run from one cell edit to a conditional costing column:

- bom_edit_qty, bom_edit_cost: change one Qty or Unit Cost cell (short).
- bom_add_part: add a part row below the last one (short).
- bom_rename_sheet: rename the BOM sheet (short).
- bom_line_total: add a Line Total column, Qty x Unit Cost (short to medium).
- bom_grand_total: a "Total" label and the SUM of the Line Total column under the table (short to medium).
- bom_sort: sort the part rows by Part No or by Unit Cost (medium).
- bom_lookup_cost: fill a missing Unit Cost from the Prices sheet (medium).
- bom_markup: an Extended column, Line Total with a markup, rounded to cents (medium).
- bom_discount_tier: a Net column, Line Total less a discount when Qty reaches a tier (medium).

Every instruction names the file, the cells and the exact values, and asks for the file to be saved in its current
format (.xlsx; Calc asks whether to keep it). The checks are existing drums_t6 kinds (`xlsx_table`, `xlsx_sheetnames`,
`all`): the whole sheet is pinned, numbers within a tolerance of under a cent, so a formula and a typed value both
pass and a wrong value, a wrong row or an unsaved file does not. Every drawn value is in `params` (lossless)."""
from __future__ import annotations

import datetime
import io

from ..core import FIXED_ZIP_TIME, HOME, Spec, normalize_zip, office_write, phrase, pick
from .lib import digest, tilde

DIRS = [f"{HOME}/Documents", f"{HOME}/Desktop"]
ASSEMBLIES = ["pump_assembly", "drone_frame", "conveyor_module", "gearbox", "sensor_board", "fan_controller",
              "robot_arm", "valve_block", "lamp_fixture", "battery_pack", "test_fixture", "enclosure"]
HEAD = ["Part No", "Description", "Qty", "Unit Cost"]
WIDTHS = {"A": 12, "B": 42, "C": 8, "D": 11, "E": 12, "F": 12}
MONEY_TOL = 0.006           # under a cent: a value rounded to the cent and the unrounded one both pass
SHORT = {"horizon": "short"}


def _screw(rng):
    m = pick(rng, [3, 4, 5, 6, 8])
    return f"Socket head cap screw M{m} x {pick(rng, [8, 10, 12, 16, 20, 25])} mm, stainless"


def _nut(rng):
    return f"Hex nut M{pick(rng, [3, 4, 5, 6, 8])}, zinc plated"


def _washer(rng):
    return f"Flat washer M{pick(rng, [3, 4, 5, 6, 8])}, A2 stainless"


def _bracket(rng):
    return f"{pick(rng, ['L', 'U', 'Z'])}-bracket, {pick(rng, [1.5, 2, 3])} mm {pick(rng, ['steel', 'aluminium'])}"


def _bearing(rng):
    return f"Ball bearing {pick(rng, ['608', '625', '6001', '6201', '688'])}-2RS"


def _cable(rng):
    return f"Cable assembly, {pick(rng, [2, 3, 4, 6])}-core, {pick(rng, [150, 300, 500, 1000])} mm"


def _conn(rng):
    return f"Connector, {pick(rng, ['JST-XH', 'Molex Micro-Fit', 'M12', 'DB9'])} {pick(rng, [2, 3, 4, 8])}-pin"


def _pcb(rng):
    return f"Controller PCB rev {pick(rng, ['A', 'B', 'C', 'D'])}, {pick(rng, [2, 4])}-layer"


def _motor(rng):
    return f"{pick(rng, ['Brushless', 'Stepper', 'Geared DC'])} motor, {pick(rng, [12, 24, 48])} V"


def _spring(rng):
    return f"Compression spring, {pick(rng, [6, 8, 10, 12])} mm OD"


def _panel(rng):
    return f"Side panel, {pick(rng, [1, 1.5, 2])} mm {pick(rng, ['ABS', 'aluminium', 'polycarbonate'])}"


def _fan(rng):
    return f"Axial fan {pick(rng, [40, 60, 80, 120])} mm, {pick(rng, [12, 24])} V"


def _psu(rng):
    return f"Power supply {pick(rng, [24, 60, 100, 150])} W, {pick(rng, [12, 24])} V out"


def _seal(rng):
    return f"O-ring {pick(rng, [10, 16, 20, 25])} x {pick(rng, [1.5, 2, 2.5])} mm, NBR"


# prefix -> (description, unit cost range in cents, quantity range)
KINDS = {
    "SCR": (_screw, (8, 95), (4, 120)), "NUT": (_nut, (3, 40), (4, 120)), "WSH": (_washer, (2, 25), (4, 120)),
    "BRK": (_bracket, (120, 1450), (1, 12)), "BRG": (_bearing, (90, 1290), (2, 16)), "CBL": (_cable, (180, 2400), (1, 8)),
    "CON": (_conn, (35, 890), (1, 24)), "PCB": (_pcb, (1800, 14900), (1, 3)), "MTR": (_motor, (1900, 18900), (1, 6)),
    "SPR": (_spring, (15, 240), (2, 24)), "PNL": (_panel, (450, 6900), (1, 6)), "FAN": (_fan, (390, 3900), (1, 4)),
    "PSU": (_psu, (1900, 12900), (1, 2)), "ORG": (_seal, (5, 120), (2, 30)),
}


def _part(rng, used):
    prefix = pick(rng, sorted(KINDS))
    desc, cents, qty = KINDS[prefix]
    while True:
        pn = f"{prefix}-{rng.randint(1000, 9999)}"
        if pn not in used:
            break
    used.add(pn)
    return [pn, desc(rng), rng.randint(*qty), rng.randint(*cents) / 100]


def _parts(rng, n, unique_costs=False):
    used = set()
    while True:
        rows = [_part(rng, used) for _ in range(n)]
        if not unique_costs or len({r[3] for r in rows}) == n:
            return rows
        used = set()


def _money(x):
    return round(x + 1e-9, 2)


def _line(r):
    return _money(r[2] * r[3])


def _path(rng):
    return f"{pick(rng, DIRS)}/bom_{pick(rng, ASSEMBLIES)}_rev{pick(rng, 'ABCDEF')}.xlsx"


def _col(i):
    return "ABCDEFGH"[i]


def bom_xlsx(sheets):
    """[(name, rows)] -> deterministic .xlsx bytes; readable column widths and two-decimal money columns."""
    import openpyxl
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets:
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(r)
        head = rows[0] if rows else []
        for j, h in enumerate(head):
            col = _col(j)
            ws.column_dimensions[col].width = WIDTHS.get(col, 12) if name == "BOM" else (12 if j == 0 else 11)
            if h in ("Unit Cost", "Line Total", "Extended", "Net"):
                for i in range(2, len(rows) + 1):
                    ws[f"{col}{i}"].number_format = "0.00"
    t = datetime.datetime(*FIXED_ZIP_TIME)
    wb.properties.created = t
    wb.properties.modified = t
    wb.properties.creator = "drums-t6"
    b = io.BytesIO()
    wb.save(b)
    return normalize_zip(b.getvalue())


def _open(path):
    return ["libreoffice", "--calc", path]


def _save(path, sheets):
    return office_write(path, bom_xlsx(sheets), "xlsx")


def _as_ods(path, sheets):
    """The right content saved in ODF (Calc's "Use ODF Format!"): bom.ods next to the untouched .xlsx."""
    return office_write(path[:-5] + ".ods", bom_xlsx(sheets), "ods")


def _other_name(path, sheets):
    return office_write(path[:-5] + "_edited.xlsx", bom_xlsx(sheets), "xlsx")


def _table(path, rows, sheet="BOM", tol=MONEY_TOL):
    return {"kind": "xlsx_table", "path": path, "sheet": sheet, "rows": rows, "tol": tol}


def _spec(family, instr, path, sheets, check, want_sheets, nm, params, difficulty, extra_allow=()):
    return Spec(family=family, app="libreoffice_calc", instruction=instr, files={path: bom_xlsx(sheets)}, check=check,
                oracle=_save(path, want_sheets), near_misses=nm, open_cmd=_open(path), allow=[path, *extra_allow],
                settle_s=8, params={**params, "path": path, "data": digest(sheets)}, difficulty=difficulty)


def _say(rng, templates, path, **kw):
    return phrase(rng, templates, f=tilde(path), **kw) + " Save the file in its current .xlsx format."


def _copy(rows):
    return [list(r) for r in rows]


# ------------------------------------------------------------------------------------------------ one cell

def _edit(rng, field):
    rows = [HEAD] + _parts(rng, rng.randint(6, 10))
    path = _path(rng)
    k = rng.randint(1, len(rows) - 1)
    ci = 2 if field == "qty" else 3
    old = rows[k][ci]
    if field == "qty":
        new = pick(rng, [v for v in range(1, max(old * 2, 12) + 1) if abs(v - old) >= 2])
    else:
        lo = max(1, int(old * 50))
        hi = max(int(old * 200) + 1, lo + 20)          # a cheap part still has values at least 5 cents away
        new = old
        while abs(new - old) < 0.05:
            new = rng.randint(lo, hi) / 100
    want = _copy(rows)
    want[k][ci] = new
    ref = f"{_col(ci)}{k + 1}"
    other_k = k + 1 if k + 1 < len(rows) else k - 1
    wrong_row = _copy(rows)
    wrong_row[other_k][ci] = new
    off = _copy(want)
    off[k][ci] = new + 1 if field == "qty" else _money(new + 1)
    wrong_col = _copy(rows)
    wrong_col[k][5 - ci] = new                         # the Qty and Unit Cost columns swapped
    label = "quantity" if field == "qty" else "unit cost"
    shown = new if field == "qty" else f"{new:.2f}"
    instr = _say(rng, [
        "In {f}, change the {lab} of part {p} (cell {r}) from {o} to {n}.",
        "The bill of materials {f} is open. Part {p} needs a {lab} of {n} instead of {o}: edit cell {r} on the BOM sheet.",
        "Update {f}: set cell {r}, the {lab} of {p}, to {n}. Change nothing else."],
        path, lab=label, p=rows[k][0], r=ref, o=old if field == "qty" else f"{old:.2f}", n=shown)
    nm = [("off_by_one", _save(path, [("BOM", off)])), ("wrong_row", _save(path, [("BOM", wrong_row)])),
          ("wrong_column", _save(path, [("BOM", wrong_col)])), ("saved_as_ods", _as_ods(path, [("BOM", want)]))]
    return _spec(f"bom_edit_{field}", instr, path, [("BOM", rows)], _table(path, want), [("BOM", want)], nm,
                 {"row": k + 1, "cell": ref, "part": rows[k][0], "old": old, "new": new}, SHORT)


def edit_qty(rng, idx):
    return _edit(rng, "qty")


def edit_cost(rng, idx):
    return _edit(rng, "cost")


def add_part(rng, idx):
    rows = [HEAD] + _parts(rng, rng.randint(6, 10))
    path = _path(rng)
    used = {r[0] for r in rows[1:]}
    new = _part(rng, used)
    want = _copy(rows) + [new]
    r = len(rows) + 1
    off = _copy(want)
    off[-1][2] = new[2] + 1
    top = [rows[0], list(new)] + _copy(rows[1:])
    no_desc = _copy(want)
    no_desc[-1][1] = None
    instr = _say(rng, [
        "Add part {p} to {f} as a new row directly below the last part (row {r}): Part No {p}, Description \"{d}\", Qty {q}, Unit Cost {c}.",
        "In {f}, append one row {r} under the existing parts with these values: {p} | {d} | {q} | {c} (Part No, Description, Qty, Unit Cost).",
        "The bill of materials {f} is missing part {p}. Enter it in row {r}: A{r} {p}, B{r} \"{d}\", C{r} {q}, D{r} {c}."],
        path, p=new[0], d=new[1], q=new[2], c=f"{new[3]:.2f}", r=r)
    nm = [("qty_off_by_one", _save(path, [("BOM", off)])), ("inserted_at_top", _save(path, [("BOM", top)])),
          ("description_missing", _save(path, [("BOM", no_desc)])),
          ("saved_under_other_name", _other_name(path, [("BOM", want)]))]
    return _spec("bom_add_part", instr, path, [("BOM", rows)], _table(path, want), [("BOM", want)], nm,
                 {"row": r, "part": new}, SHORT)


RENAMES = ["BOM_Rev", "Parts", "Released", "Build_List", "Costed", "Final_BOM", "Assembly"]


def rename_sheet(rng, idx):
    rows = [HEAD] + _parts(rng, rng.randint(6, 10))
    path = _path(rng)
    new = f"{pick(rng, RENAMES)}{rng.randint(2, 99)}"
    instr = _say(rng, [
        "In {f}, rename the sheet \"BOM\" to \"{n}\" (exact spelling).",
        "The workbook {f} has one sheet called BOM. Give it the name {n}.",
        "Rename the BOM tab of {f} to {n}; the parts list itself stays as it is."], path, n=new)
    check = {"kind": "all", "checks": [{"kind": "xlsx_sheetnames", "path": path, "names": [new]},
                                       _table(path, rows, sheet=new)]}
    nm = [("wrong_spelling", _save(path, [(new.lower(), rows)])),
          ("sheet_added_not_renamed", _save(path, [("BOM", rows), (new, [["Part No"]])])),
          ("saved_as_ods", _as_ods(path, [(new, rows)]))]
    return _spec("bom_rename_sheet", instr, path, [("BOM", rows)], check, [(new, rows)], nm, {"new": new}, SHORT)


# ------------------------------------------------------------------------------------------------ computed columns

def line_total(rng, idx):
    rows = [HEAD] + _parts(rng, rng.randint(6, 10))
    path = _path(rng)
    n = len(rows)

    def col(fn, header="Line Total", shift=False):
        vals = [fn(r) for r in rows[1:]]
        if shift:
            vals = [None] + vals[:-1]
        return [rows[0] + [header]] + [list(r) + [v] for r, v in zip(rows[1:], vals)]
    want = col(_line)
    instr = _say(rng, [
        "In {f}, add a Line Total column: put the header \"Line Total\" in E1 and, in E2 to E{n}, each part's Qty times its Unit Cost (C times D).",
        "Give every part in {f} its line total. Column E gets the header Line Total, and each row from 2 to {n} gets Qty x Unit Cost for that row.",
        "Open {f}. In cell E1 type Line Total, then fill E2:E{n} with =C2*D2 and so on down to row {n} (Qty multiplied by Unit Cost)."],
        path, n=n)
    nm = [("sum_not_product", _save(path, [("BOM", col(lambda r: _money(r[2] + r[3])))])),
          ("shifted_one_row", _save(path, [("BOM", col(_line, shift=True))])),
          ("missing_header", _save(path, [("BOM", col(_line, header=None))])),
          ("saved_as_ods", _as_ods(path, [("BOM", want)]))]
    return _spec("bom_line_total", instr, path, [("BOM", rows)], _table(path, want), [("BOM", want)], nm,
                 {"rows": n - 1}, {"horizon": "short", "skills": ["formula_fill"]})


def _with_lines(rng, n=None, unique_costs=False):
    parts = _parts(rng, n or rng.randint(6, 10), unique_costs)
    return [HEAD + ["Line Total"]] + [p + [_line(p)] for p in parts]


def grand_total(rng, idx):
    rows = _with_lines(rng)
    path = _path(rng)
    n = len(rows)
    r = n + 1
    total = _money(sum(x[4] for x in rows[1:]))

    def tail(label, value, at=r):
        out = _copy(rows)
        while len(out) < at:
            out.append([None] * 5)
        out[at - 1:] = [[None, None, None, label, value]]
        return out
    want = tail("Total", total)
    instr = _say(rng, [
        "Under the parts list in {f}, type Total in D{r} and put the sum of the Line Total column (E2:E{n}) in E{r}.",
        "In {f}, add a grand total: cell D{r} holds the word Total and cell E{r} the SUM of E2 to E{n}.",
        "The bill of materials {f} needs its total cost. Enter Total in D{r} and =SUM(E2:E{n}) in E{r}."],
        path, r=r, n=n)
    nm = [("last_row_missed", _save(path, [("BOM", tail("Total", _money(total - rows[-1][4])))])),
          ("sum_of_qty", _save(path, [("BOM", tail("Total", sum(x[2] for x in rows[1:])))])),
          ("one_row_lower", _save(path, [("BOM", tail("Total", total, at=r + 1))])),
          ("label_missing", _save(path, [("BOM", tail(None, total))]))]
    return _spec("bom_grand_total", instr, path, [("BOM", rows)], _table(path, want), [("BOM", want)], nm,
                 {"row": r, "total": total}, {"horizon": "short", "skills": ["formula"]})


def sort_parts(rng, idx):
    rows = [HEAD] + _parts(rng, rng.randint(6, 10), unique_costs=True)
    path = _path(rng)
    by = pick(rng, ["part", "cost"])
    ki, desc = (0, False) if by == "part" else (3, True)
    body = sorted(rows[1:], key=lambda x: x[ki], reverse=desc)
    if body == rows[1:]:
        rows = [rows[0]] + body[::-1]
    want = [rows[0]] + body
    only_col = [rows[0]] + _copy(rows[1:])
    for i, x in enumerate(only_col[1:]):
        x[ki] = body[i][ki]
    other = 1 if by == "part" else 2
    wrong_key = [rows[0]] + sorted(rows[1:], key=lambda x: (x[other], x[0]))
    if wrong_key == want:
        wrong_key = [rows[0]] + body[1:] + body[:1]
    what = ("by Part No from A to Z" if by == "part" else "by Unit Cost, most expensive first (descending)")
    instr = _say(rng, [
        "Sort the part rows of {f} {w}. Keep the header in row 1 and keep each row's cells together.",
        "In {f}, reorder the parts {w}; whole rows move together and the header stays on top.",
        "The bill of materials {f} should list its parts {w}. Sort rows 2 to {n} accordingly."],
        path, w=what, n=len(rows))
    nm = [("reverse_order", _save(path, [("BOM", [rows[0]] + body[::-1])])),
          ("column_only", _save(path, [("BOM", only_col)])),
          ("wrong_key", _save(path, [("BOM", wrong_key)])),
          ("saved_as_ods", _as_ods(path, [("BOM", want)]))]
    return _spec("bom_sort", instr, path, [("BOM", rows)], _table(path, want), [("BOM", want)], nm,
                 {"by": by, "desc": desc}, {"horizon": "medium", "skills": ["dialog", "ordering"]})


def lookup_cost(rng, idx):
    parts = _parts(rng, rng.randint(6, 10), unique_costs=True)
    path = _path(rng)
    extra = _parts(rng, rng.randint(2, 4))
    extra = [e for e in extra if e[0] not in {p[0] for p in parts}]
    prices = [["Part No", "Unit Cost"]] + [[p[0], p[3]] for p in parts + extra]
    body = prices[1:]
    rng.shuffle(body)
    prices = [prices[0]] + body
    k = rng.randint(1, len(parts))
    pn, cost = parts[k - 1][0], parts[k - 1][3]
    rows = [HEAD] + _copy(parts)
    rows[k][3] = None
    want = [HEAD] + _copy(parts)
    pi = [x[0] for x in prices].index(pn)
    neighbour = prices[pi + 1 if pi + 1 < len(prices) else pi - 1][1]
    if abs(neighbour - cost) <= MONEY_TOL:
        neighbour = _money(cost + 1)
    wrong_price = [HEAD] + _copy(parts)
    wrong_price[k][3] = neighbour
    wrong_cell = _copy(rows)
    wrong_cell[k] = wrong_cell[k] + [cost]
    r = k + 1
    instr = _say(rng, [
        "In {f}, the Unit Cost of part {p} (cell D{r} on the BOM sheet) is empty. Look up {p} on the Prices sheet and enter its unit cost in D{r}.",
        "Cell D{r} of the BOM sheet in {f} is blank. Fill it with the unit cost the Prices sheet lists for part {p}. Leave the Prices sheet as it is.",
        "Complete {f}: part {p} has no unit cost on the BOM sheet (D{r}). Copy its price from the Prices sheet into D{r}."],
        path, p=pn, r=r)
    sheets = [("BOM", rows), ("Prices", prices)]
    want_sheets = [("BOM", want), ("Prices", prices)]
    check = {"kind": "all", "checks": [_table(path, want), _table(path, prices, sheet="Prices")]}
    nm = [("neighbour_price", _save(path, [("BOM", wrong_price), ("Prices", prices)])),
          ("wrong_cell", _save(path, [("BOM", wrong_cell), ("Prices", prices)])),
          ("prices_sheet_deleted", _save(path, [("BOM", want)])),
          ("saved_as_ods", _as_ods(path, want_sheets))]
    return _spec("bom_lookup_cost", instr, path, sheets, check, want_sheets, nm, {"row": r, "part": pn, "cost": cost},
                 {"horizon": "medium", "skills": ["multi_sheet", "lookup"]})


def markup(rng, idx):
    pcts = [5, 8, 10, 12, 15, 18, 20, 25, 30]
    for _ in range(200):
        rows = _with_lines(rng)
        pct = pick(rng, pcts)
        wrong_pct = pick(rng, [p for p in pcts if p != pct])
        factor = (100 + pct) / 100
        ext = [_money(x[4] * factor) for x in rows[1:]]
        # every row's markup is bigger than the tolerance, so a row left without it fails; some part has Qty > 1, so
        # marking up the unit cost instead of the line total fails
        if all(e - x[4] > 2 * MONEY_TOL for e, x in zip(ext, rows[1:])) and any(x[2] > 1 for x in rows[1:]):
            break
    else:
        raise RuntimeError("no usable markup table after 200 draws")
    path = _path(rng)
    n = len(rows)

    def col(vals, header="Extended"):
        return [rows[0] + [header]] + [list(x) + [v] for x, v in zip(rows[1:], vals)]
    want = col(ext)
    instr = _say(rng, [
        "In {f}, add an Extended column with a {p}% markup: header \"Extended\" in F1, and in F2 to F{n} each row's Line Total times {x}, rounded to 2 decimal places.",
        "Price the parts in {f} with a {p}% markup. Column F, headed Extended, holds Line Total x {x} for every part row (rows 2 to {n}), rounded to the cent.",
        "Open {f}. Type Extended in F1, then fill F2:F{n} with =ROUND(E2*{x};2) and so on: the line total plus {p}% markup."],
        path, p=pct, x=f"{factor:g}", n=n)
    nm = [("markup_not_applied", _save(path, [("BOM", col([x[4] for x in rows[1:]]))])),
          ("wrong_markup", _save(path, [("BOM", col([_money(x[4] * (100 + wrong_pct) / 100) for x in rows[1:]]))])),
          ("unit_cost_not_line_total", _save(path, [("BOM", col([_money(x[3] * factor) for x in rows[1:]]))])),
          ("saved_as_ods", _as_ods(path, [("BOM", want)]))]
    return _spec("bom_markup", instr, path, [("BOM", rows)], _table(path, want), [("BOM", want)], nm,
                 {"pct": pct, "rows": n - 1}, {"horizon": "medium", "skills": ["formula_fill", "rounding"]})


def discount_tier(rng, idx):
    for _ in range(200):
        rows = _with_lines(rng)
        qtys = sorted({x[2] for x in rows[1:]})
        tiers = [t for t in qtys if 2 <= sum(x[2] >= t for x in rows[1:]) <= len(rows) - 3]
        if not tiers:
            continue
        tier = pick(rng, tiers)
        pct = pick(rng, [5, 10, 15, 20])
        net = [_money(x[4] * (100 - pct) / 100) if x[2] >= tier else x[4] for x in rows[1:]]
        hit = [x for x in rows[1:] if x[2] >= tier]
        # every discounted line differs from its undiscounted value by more than the tolerance; some row sits exactly
        # on the tier or the "greater than" near miss would equal the answer
        miss = [x for x in rows[1:] if x[2] < tier]
        if (all(x[4] * pct / 100 > 2 * MONEY_TOL for x in hit) and any(x[2] == tier for x in hit)
                and any(x[4] * pct / 100 > 2 * MONEY_TOL for x in miss)):
            break
    else:
        raise RuntimeError("no usable discount tier after 200 tables")
    path = _path(rng)
    n = len(rows)

    def col(vals, header="Net"):
        return [rows[0] + [header]] + [list(x) + [v] for x, v in zip(rows[1:], vals)]
    want = col(net)
    every = [_money(x[4] * (100 - pct) / 100) for x in rows[1:]]
    strict = [_money(x[4] * (100 - pct) / 100) if x[2] > tier else x[4] for x in rows[1:]]
    inverted = [x[4] if x[2] >= tier else _money(x[4] * (100 - pct) / 100) for x in rows[1:]]
    instr = _say(rng, [
        "In {f}, add a Net column: header \"Net\" in F1, and for each part row (2 to {n}) the Line Total less {p}% when Qty is {t} or more, otherwise the Line Total unchanged. Round to 2 decimal places.",
        "Apply the volume discount in {f}: column F, headed Net, gets each row's Line Total, reduced by {p}% for parts with a Qty of at least {t}. Fill rows 2 to {n}, rounded to the cent.",
        "Open {f}. Type Net in F1. In F2:F{n} put =IF(C2>={t};ROUND(E2*{x};2);E2) and so on: a {p}% discount on lines with Qty {t} or more."],
        path, p=pct, t=tier, n=n, x=f"{(100 - pct) / 100:g}")
    nm = [("discount_on_every_row", _save(path, [("BOM", col(every))])),
          ("tier_exclusive", _save(path, [("BOM", col(strict))])),
          ("tier_inverted", _save(path, [("BOM", col(inverted))])),
          ("saved_as_ods", _as_ods(path, [("BOM", want)]))]
    return _spec("bom_discount_tier", instr, path, [("BOM", rows)], _table(path, want), [("BOM", want)], nm,
                 {"pct": pct, "tier": tier, "rows": n - 1}, {"horizon": "medium", "skills": ["conditional_formula", "rounding"]})


FAMILIES = {"bom_edit_qty": (edit_qty, 24), "bom_edit_cost": (edit_cost, 24), "bom_add_part": (add_part, 24),
            "bom_rename_sheet": (rename_sheet, 24), "bom_line_total": (line_total, 24),
            "bom_grand_total": (grand_total, 24), "bom_sort": (sort_parts, 24), "bom_lookup_cost": (lookup_cost, 24),
            "bom_markup": (markup, 24), "bom_discount_tier": (discount_tier, 24)}
