"""Hard families: several precise rules over messy inputs, every output checked, all or nothing.

The medium families state a few rules over clean data, and a frontier model solves nearly all of them. These add what
real office work has: inputs spread over files and sheets, values written in more than one format, records that look
like matches and are not, and two or three outputs that must all be right. Each variant has a level (1 to 4, from its
index) that adds rules on top of the previous level, so a pilot can place a model on the curve. Level 4 gives one key
input as a scanned image (a PNG with no text layer: the agent must read it on screen; a shell cannot), or, for the two
text families, compressed and local-time logs and fragments spread over folders with inconsistent front matter. Level
5 scales that up: two-page statements and long scanned lists, report sections whose text exists only as a scan and
must be transcribed exactly, and a scanned note of request ids to leave out of the log counts:

- hard_reconcile: bank payments against open invoices (a CSV and a workbook); the unpaid invoices and the paid total.
- hard_contacts_merge: two contact lists (CSV and workbook, different date formats) merged into one, one row per email.
- hard_report_assemble: a report built from text fragments with front matter (status, order, revision) in Writer.
- hard_inventory_valuation: a valuation sheet added to a three-sheet workbook, by warehouse, with exclusions.
- hard_log_triage: error counts per component from service logs, inside a time window, and the slowest request.

Every drawn parameter is in `params` (lossless). The checkers are existing kinds of drums_t6 (`all` of several
sub-checks), so the verifier the hosts run is not changed."""
from __future__ import annotations

import datetime
import gzip
import io

from ..core import HOME, Spec, office_write, phrase, pick, sha256, write_file_steps
from ..data import CITIES, FIRST, LAST, PRODUCTS, csv_bytes, docx_bytes, sentence, xlsx_bytes
from .lib import digest, tilde

BASES = [f"{HOME}/Documents", f"{HOME}/Desktop"]


def level_of(idx: int) -> int:
    """1, 2, 3, 4, 5, 1, 2, ...: every split of consecutive indices gets the same mix. A level's variants depend only on
    (seed, family, index), so a level-k variant is the same bytes whichever index rotation produced it."""
    return 1 + idx % 5


def table_png(title: str, rows: list, note: str = "") -> bytes:
    """A scanned-looking table: deterministic PNG bytes (Pillow's bundled font, fixed size, no metadata)."""
    from PIL import Image, ImageDraw, ImageFont
    f, fb = ImageFont.load_default(size=20), ImageFont.load_default(size=26)
    cells = [[str(v) for v in r] for r in rows]
    widths = [max(int(f.getlength(r[i])) for r in cells) + 36 for i in range(len(cells[0]))]
    w, lh = max(sum(widths) + 60, 640), 34
    h = 110 + lh * len(cells) + (50 if note else 20)
    im = Image.new("RGB", (w, h), (250, 249, 245))
    d = ImageDraw.Draw(im)
    d.text((30, 24), title, font=fb, fill=(20, 20, 20))
    y = 80
    for k, r in enumerate(cells):
        x = 30
        if k == 0:
            d.line((30, y + lh - 4, w - 30, y + lh - 4), fill=(60, 60, 60), width=2)
        for i, v in enumerate(r):
            d.text((x, y), v, font=f, fill=(25, 25, 25))
            x += widths[i]
        y += lh
    if note:
        d.text((30, y + 14), note, font=f, fill=(70, 70, 70))
    b = io.BytesIO()
    im.save(b, format="PNG", optimize=False)
    return b.getvalue()


def text_png(text: str, width_chars: int = 58) -> bytes:
    """A scanned page of plain text: long lines wrap at `width_chars`, blank lines stay. Deterministic PNG bytes."""
    import textwrap

    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.load_default(size=22)
    out = []
    for line in text.split("\n"):
        out += textwrap.wrap(line, width_chars) or [""]
    w, lh = 60 + max(int(f.getlength(x)) for x in out if x) + 20, 34
    im = Image.new("RGB", (max(w, 640), 60 + lh * len(out)), (251, 250, 246))
    d = ImageDraw.Draw(im)
    for i, line in enumerate(out):
        d.text((40, 30 + i * lh), line, font=f, fill=(25, 25, 25))
    b = io.BytesIO()
    im.save(b, format="PNG", optimize=False)
    return b.getvalue()


def _money(x: float) -> str:
    return f"{x:.2f}"


def _write(path: str, data: bytes) -> list:
    return write_file_steps(path, data)


# ------------------------------------------------------------------------------------------------ reconcile

SUFFIX = ["Ltd", "GmbH", "LLC", "SA", "Inc", "BV"]
NOISE = ["CARD FEE", "SALARY RUN", "OFFICE RENT", "TRANSFER TO SAVINGS", "BANK CHARGES", "INTEREST", "TAX OFFICE"]
REF_FORMS = ["INV-{n}", "Inv {n}", "INVOICE #{n}", "inv.{n}", "ref INV{n}"]


def _date(rng, used, year=2026):
    while True:
        d = f"{year}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        if d not in used:
            used.add(d)
            return d


def reconcile(rng, idx):
    lv = level_of(idx)
    tag = f"{pick(rng, ['q1', 'q2', 'q3', 'q4'])}_{rng.randint(100, 999)}"
    d = f"{pick(rng, BASES)}/finance_{tag}"
    big = lv >= 5
    nums = rng.sample(range(1000, 9999), 30 if big else 18)
    dues: set = set()
    names = rng.sample(LAST, 16 if big else 10)
    n_open = rng.randint(14, 18) if big else rng.randint(7, 10)
    open_inv = []
    for i in range(n_open):
        open_inv.append({"n": nums[i], "cust": f"{names[i % len(names)]} {pick(rng, SUFFIX)}",
                         "amt": rng.randint(12000, 980000) / 100, "due": _date(rng, dues)})
    archive = [{"n": nums[n_open + i], "cust": f"{pick(rng, LAST)} {pick(rng, SUFFIX)}",
                "amt": rng.randint(12000, 980000) / 100, "due": _date(rng, dues, 2025)} for i in range(5)] if lv >= 2 else []
    bank, bdates = [], set()

    def ref(n):
        return pick(rng, REF_FORMS).format(n=n)

    def pay(inv, amt, prefix=""):
        bank.append([_date(rng, bdates), f"{prefix}{inv['cust'].upper()} {ref(inv['n'])}".strip(), amt])
    order = list(range(n_open))
    rng.shuffle(order)
    paid_full = order[:n_open // 2]
    rest = order[n_open // 2:]
    for i in paid_full:
        pay(open_inv[i], open_inv[i]["amt"])
    partial = split = None
    if lv >= 2:
        partial = rest[0]                                       # less than the amount: still unpaid
        pay(open_inv[partial], round(open_inv[partial]["amt"] - rng.randint(1000, 5000) / 100, 2))
        a = archive[0]                                          # an archived invoice paid now: not an open one
        pay(a, a["amt"])
    if lv >= 3:
        split = rest[1]                                         # two payments that add up exactly: paid
        amt = open_inv[split]["amt"]
        first = round(amt * rng.choice([0.3, 0.4, 0.5, 0.6]), 2)
        pay(open_inv[split], first)
        pay(open_inv[split], round(amt - first, 2))
        r = paid_full[0]                                        # a refund on a paid invoice: ignored
        pay(open_inv[r], -round(rng.randint(500, 3000) / 100, 2), prefix="REFUND ")
    for _ in range(rng.randint(6, 9) if big else rng.randint(3, 5)):
        bank.append([_date(rng, bdates), f"{pick(rng, NOISE)} {rng.randint(10, 99)}", -rng.randint(1000, 90000) / 100])
    bank.sort(key=lambda r: r[0])
    paid = set(paid_full) | ({split} if split is not None else set())

    def fmt_amt(x):
        return f"{x:,.2f}" if lv >= 3 else f"{x:.2f}"
    bank_rows = [["Date", "Description", "Amount"]] + [[a, b, fmt_amt(c)] for a, b, c in bank]
    scan = lv >= 4
    inv_rows = [["Invoice", "Customer", "Amount", "Due"]] + [[f"INV-{v['n']}", v["cust"], v["amt"], v["due"]] for v in open_inv]
    sheets = [("Open", inv_rows)]
    if archive:
        sheets.append(("Archive", [["Invoice", "Customer", "Amount", "Due"]] +
                       [[f"INV-{v['n']}", v["cust"], v["amt"], v["due"]] for v in archive]))
    bank_p, inv_p = (f"{d}/bank_statement_{tag}.png" if scan else f"{d}/bank_{tag}.csv"), f"{d}/invoices_{tag}.xlsx"
    bank_bytes = table_png(f"Statement {tag.upper()} - account 4471", bank_rows, "Amounts in EUR. Page 1 of 1.") if scan else csv_bytes(bank_rows)
    pages = {}
    if big:                                                 # two pages, the header repeated
        half = (len(bank_rows) + 1) // 2
        bank_p = f"{d}/bank_statement_{tag}_p1.png"
        pages = {bank_p: table_png(f"Statement {tag.upper()} - account 4471", bank_rows[:half], "Amounts in EUR. Page 1 of 2."),
                 f"{d}/bank_statement_{tag}_p2.png": table_png(f"Statement {tag.upper()} - account 4471 (continued)",
                                                               [bank_rows[0]] + bank_rows[half:], "Page 2 of 2.")}
        bank_bytes = pages[bank_p]
    out_csv, out_txt = f"{d}/unpaid.csv", f"{d}/paid_total.txt"

    def unpaid_rows(paid_set, key=lambda v: v["due"]):
        rows = sorted((open_inv[i] for i in range(n_open) if i not in paid_set), key=key)
        return [["Invoice", "Customer", "Amount", "Due"]] + [[f"INV-{v['n']}", v["cust"], _money(v["amt"]), v["due"]] for v in rows]

    def total(paid_set, extra=0.0):
        return _money(sum(open_inv[i]["amt"] for i in paid_set) + extra)
    want_rows, want_total = unpaid_rows(paid), total(paid)
    check = {"kind": "all", "checks": [
        {"kind": "csv_table", "path": out_csv, "rows": want_rows, "tol": 0.005},
        {"kind": "text_file", "path": out_txt, "mode": "number", "expected": want_total, "tol": 0.005},
        {"kind": "files_state", "must_exist": {p: sha256(b) for p, b in (pages or {bank_p: bank_bytes}).items()}}]}

    def sol(rows, tot):
        return _write(out_csv, csv_bytes(rows)) + _write(out_txt, (tot + "\n").encode())
    nm = [("sorted_by_invoice", sol(unpaid_rows(paid, key=lambda v: v["n"]), want_total)),
          ("total_missing", _write(out_csv, csv_bytes(want_rows))),
          ("one_paid_listed", sol(unpaid_rows(paid - {paid_full[-1]}), want_total))]
    if lv >= 2:
        nm.append(("partial_counted_paid", sol(unpaid_rows(paid | {partial}), total(paid | {partial}))))
        nm.append(("archive_counted", sol(want_rows, total(paid, archive[0]["amt"]))))
    if lv >= 3:
        nm.append(("split_not_added", sol(unpaid_rows(paid - {split}), total(paid - {split}))))
    rules = ("An open invoice (sheet Open) is paid when the positive bank amounts whose description mentions its number "
             "(written in any form, e.g. INV-1234, Inv 1234 or INVOICE #1234) add up to exactly its amount")
    if lv >= 2:
        rules += "; a smaller amount is a partial payment and the invoice stays unpaid; invoices on any other sheet are not open"
    if lv >= 3:
        rules += "; one invoice may be paid in several payments; negative amounts are refunds and change nothing"
    if big:
        p2 = [p for p in pages if p != bank_p][0]
        rules = (f"The bank statement is scanned on two pages, {tilde(bank_p)} and {tilde(p2)} (images: read them on "
                 "screen). " + rules)
    elif scan:
        rules = f"{tilde(bank_p)} is a scanned bank statement (an image: read it on screen). " + rules
    instr = phrase(rng, [
        "Reconcile {b} against {x}. {r}. Write {u}: the open invoices that are not paid, with the header "
        "Invoice,Customer,Amount,Due, one row per invoice as in the sheet (amount with two decimals), sorted by Due date, "
        "earliest first. Write {t}: the sum of the amounts of the paid open invoices, two decimals, nothing else. "
        "Do not change the bank file.",
        "Match the payments in the bank export {b} to the invoices in {x}. {r}. Then create {u} (columns "
        "Invoice,Customer,Amount,Due; the unpaid open invoices, earliest Due first, amounts with two decimals) and {t} "
        "(only the total of the paid open invoices, two decimals). Leave {b} unchanged.",
        "Using {b} and the workbook {x}, find which open invoices are paid. {r}. Save the unpaid ones to {u} with the "
        "header Invoice,Customer,Amount,Due, ordered by Due ascending (two-decimal amounts), and put the total amount of "
        "the paid open invoices in {t} as a single number with two decimals. The bank file must stay as it is."],
        b=tilde(bank_p), x=tilde(inv_p), r=rules, u=tilde(out_csv), t=tilde(out_txt))
    return Spec(family="hard_reconcile", app="libreoffice_calc", instruction=instr,
                files={**(pages or {bank_p: bank_bytes}), inv_p: xlsx_bytes(sheets)}, check=check,
                oracle=sol(want_rows, want_total), near_misses=nm, open_cmd=["nautilus", d], allow=[out_csv, out_txt],
                settle_s=3, multi_app=True,
                difficulty={"horizon": "long", "level": lv, "skills": ["multi_file_join", "format_variants", "rule_retention"] + (["read_scan"] if scan else []) + (["long_scan"] if big else [])},
                params={"dir": d, "level": lv, "data": digest([bank_rows, sheets])})


# ------------------------------------------------------------------------------------------------ contacts merge

DOMAINS = ["mail.com", "post.net", "acme.io", "corp.org", "inbox.eu", "web.de"]
BLOCKED = ["example.org", "test.invalid", "mailinator.com"]


def _phone(rng):
    return f"+1 ({rng.randint(200, 989)}) {rng.randint(200, 989)}-{rng.randint(1000, 9999)}"


def _dmy(iso):
    y, m, d = iso.split("-")
    return f"{d}.{m}.{y}"


def contacts_merge(rng, idx):
    lv = level_of(idx)
    tag = rng.randint(100, 999)
    d = f"{pick(rng, BASES)}/contacts_{tag}"
    n = rng.randint(22, 26) if lv >= 5 else rng.randint(9, 13)
    people, seen = [], set()
    while len(people) < n:
        f, l = pick(rng, FIRST), pick(rng, LAST)
        email = f"{f.lower()}.{l.lower()}@{pick(rng, DOMAINS)}"
        if email in seen:
            continue
        seen.add(email)
        people.append({"first": f, "last": l, "email": email})
    if lv >= 2:
        for _ in range(2):
            f, l = pick(rng, FIRST), pick(rng, LAST)
            e = f"{f.lower()}{rng.randint(1, 99)}@{pick(rng, BLOCKED)}"
            if e not in seen:
                seen.add(e)
                people.append({"first": f, "last": l, "email": e})
    dates: set = set()
    crm, sign = [], []                       # records: (first, last, email as written, updated iso, phone or None)

    def variant(e):
        if lv < 2:
            return e
        return pick(rng, [e, e.upper(), f" {e}", e.capitalize(), f"{e} "])
    for p in people:
        where = pick(rng, ["crm", "sign", "both", "both"])
        if where in ("crm", "both"):
            crm.append((p["first"], p["last"], variant(p["email"]), _date(rng, dates), _phone(rng)))
            if lv >= 3 and rng.random() < 0.4:   # the CRM holds the same person twice
                crm.append((p["first"], pick(rng, LAST), variant(p["email"]), _date(rng, dates), _phone(rng)))
        if where in ("sign", "both"):
            last = p["last"] if rng.random() < 0.6 else pick(rng, LAST)   # a changed surname on the newer record
            sign.append((p["first"], last, variant(p["email"]), _date(rng, dates), None))
    rng.shuffle(crm)
    rng.shuffle(sign)
    groups: dict = {}
    for r in crm + sign:
        groups.setdefault(r[2].strip().lower(), []).append(r)

    def digits(ph):
        return "".join(c for c in ph if c.isdigit())

    def result(keep_blocked=False, newest=True, phone_digits=lv >= 3, raw_email=False):
        rows = []
        for e in sorted(groups):
            if not keep_blocked and lv >= 2 and e.split("@")[1] in BLOCKED:
                continue
            recs = sorted(groups[e], key=lambda r: r[3])
            pick_r = recs[-1] if newest else recs[0]
            crm_recs = sorted((r for r in recs if r[4]), key=lambda r: r[3])
            ph = crm_recs[-1][4] if crm_recs else ""
            if phone_digits:
                ph = digits(ph)
            rows.append([f"{pick_r[0]} {pick_r[1]}", pick_r[2] if raw_email else e, ph])
        return [["Name", "Email", "Phone"]] + rows
    want = result()
    crm_p, sign_p, block_p = f"{d}/crm_export.csv", f"{d}/signups_{tag}.xlsx", f"{d}/blocklist.txt"
    out = f"{d}/contacts_clean.csv"
    crm_rows = [["Name", "Email", "Phone", "Updated"]] + [[f"{a} {b}", e, ph, u] for a, b, e, u, ph in crm]
    sign_rows = [["First", "Last", "Email", "Updated"]] + [[a, b, e, _dmy(u)] for a, b, e, u, _ in sign]
    scan = lv >= 4
    if scan:
        sign_p = f"{d}/signup_sheet_{tag}.png"
        files = {crm_p: csv_bytes(crm_rows),
                 sign_p: table_png(f"Event sign-ups #{tag}", [[a, b, e.strip(), u] for a, b, e, u in sign_rows], "Dates are day.month.year.")}
    else:
        files = {crm_p: csv_bytes(crm_rows), sign_p: xlsx_bytes([("Signups", sign_rows)])}
    if lv >= 2:
        files[block_p] = ("\n".join(BLOCKED) + "\n").encode()
    check = {"kind": "all", "checks": [{"kind": "csv_table", "path": out, "rows": want},
                                       {"kind": "files_state", "must_exist": {crm_p: sha256(files[crm_p])}}]}
    cands = [("oldest_kept", result(newest=False)), ("emails_as_written", result(raw_email=True)),
             ("unsorted", [want[0]] + list(reversed(want[1:]))),
             ("phones_left_out", [want[0]] + [[r[0], r[1], ""] for r in want[1:]])]
    if lv >= 2:
        cands.append(("blocked_kept", result(keep_blocked=True)))
    if lv >= 3:
        cands.append(("phone_as_written", result(phone_digits=False)))
    nm = [(k, _write(out, csv_bytes(r))) for k, r in cands if r != want]
    # at least three broken solutions (the verifier audit's floor); these use no randomness, so the task and the oracle
    # stay as they were, and a variant that already had three keeps its list
    extra = [("header_missing", _write(out, csv_bytes(want[1:]))),
             ("one_person_left_out", _write(out, csv_bytes(want[:-1]))),
             ("crm_changed", _write(out, csv_bytes(want)) + _write(crm_p, files[crm_p] + b"x\n"))]
    for k, acts in extra:
        if len(nm) >= 3:
            break
        if k == "one_person_left_out" and len(want) < 3:
            continue
        nm.append((k, acts))
    rules = ("one row per person, where the same email address (ignoring upper/lower case and surrounding spaces) means "
             "the same person; Name is \"First Last\" from that person's most recently updated record in either list; "
             "Email in lower case; Phone from that person's most recent record in the CRM export that has one (empty when "
             "the person is only in the sign-ups)")
    if lv >= 3:
        rules += ", written as digits only"
    else:
        rules += ", written as it is there"
    if lv >= 2:
        rules += f"; leave out every address whose domain is listed in {tilde(block_p)}"
    if scan:
        rules += f". The sign-ups are only on paper: {tilde(sign_p)} is a scan of the sheet (an image; read it on screen)"
    instr = phrase(rng, [
        "Merge the contact lists {c} (dates as YYYY-MM-DD) and {s} (sheet Signups, dates as DD.MM.YYYY) into {o} with "
        "the header Name,Email,Phone: {r}. Sort the rows by Email in plain character (ASCII) order. Do not change {c}.",
        "Build {o} (columns Name,Email,Phone, rows sorted by Email in plain character order) from the CRM export {c} and the sign-up workbook {s}. "
        "The CRM writes Updated as YYYY-MM-DD, the sign-ups as DD.MM.YYYY. Rules: {r}. Keep {c} unchanged.",
        "Combine {c} and the Signups sheet of {s} into one clean list {o} with the header Name,Email,Phone and the rows "
        "in Email order (plain ASCII order): {r}. Note the date formats: YYYY-MM-DD in the CSV, DD.MM.YYYY in the workbook. {c} must not "
        "change."], c=tilde(crm_p), s=tilde(sign_p), o=tilde(out), r=rules)
    return Spec(family="hard_contacts_merge", app="libreoffice_calc", instruction=instr, files=files, check=check,
                oracle=_write(out, csv_bytes(want)), near_misses=nm,
                open_cmd=["nautilus", d], allow=[out], settle_s=3, multi_app=True,
                difficulty={"horizon": "long", "level": lv, "skills": ["dedupe", "date_formats", "rule_retention"]},
                params={"dir": d, "level": lv, "data": digest([crm_rows, sign_rows])})


# ------------------------------------------------------------------------------------------------ report assemble

CODENAMES = ["Project Falcon", "Project Ember", "Project Juniper", "Project Harbor"]
PRODUCT_NAMES = ["Atlas Suite", "Nimbus Desk", "Orbit Ledger", "Quartz Hub"]
SECTION_TITLES = ["Background", "Goals", "Scope", "Timeline", "Budget", "Risks", "Staffing", "Vendors", "Open questions",
                  "Next steps", "Metrics", "Dependencies"]


def report_assemble(rng, idx):
    lv = level_of(idx)
    tag = rng.randint(100, 999)
    d = f"{pick(rng, BASES)}/sections_{tag}"
    code, prod = pick(rng, CODENAMES), pick(rng, PRODUCT_NAMES)
    n = rng.randint(6, 8)
    titles = rng.sample(SECTION_TITLES, n)
    frags = []
    orders = rng.sample(range(1, 40), n + 2)
    for i, t in enumerate(titles):
        body = [sentence(rng, i) for _ in range(rng.randint(1, 2))]
        if lv >= 3 and rng.random() < 0.6:
            body[0] = f"{code} {body[0][0].lower()}{body[0][1:]}"
        status = "final" if rng.random() < 0.7 else "draft"
        frags.append({"title": t, "order": orders[i], "status": status, "rev": 1, "body": body})
    if not any(f["status"] == "draft" for f in frags):
        frags[0]["status"] = "draft"
    for f in frags[1:]:                                          # at least three final sections, one draft kept
        if sum(x["status"] == "final" for x in frags) >= 3:
            break
        f["status"] = "final"
    if lv >= 2:
        keep = [f for f in frags if f["status"] == "final"]
        base = pick(rng, keep)                                   # a newer revision of a final section
        frags.append({"title": base["title"], "order": orders[n], "status": "final", "rev": 2,
                      "body": [sentence(rng, 50), sentence(rng, 51)]})
        victim = pick(rng, [f for f in frags if f["status"] == "final" and f is not base and f["rev"] == 1])
        victim["status"] = "superseded"
    if lv >= 3:
        t = f"{code} rollout"
        frags.append({"title": t, "order": orders[n + 1], "status": "final", "rev": 1,
                      "body": [f"{code} ships to the {pick(rng, CITIES)} office first."]})
    names = rng.sample(range(10, 99), len(frags))
    files = {}

    def key(k):
        return pick(rng, [k, k.capitalize(), k.upper()]) if lv >= 4 else k
    for f, nm_ in zip(frags, names):
        slug = f["title"].lower().replace(" ", "_")
        st = pick(rng, [f["status"], f["status"].capitalize(), f["status"].upper()]) if lv >= 4 else f["status"]
        f["late"] = lv >= 4 and rng.random() < 0.5
        txt = (f"{key('title')}: {f['title']}\n{key('order')}: {f['order']}\n{key('status')}: {st}\n"
               + (f"{key('rev')}: {f['rev']}\n" if lv >= 2 else "") + "---\n" + "\n\n".join(f["body"]) + "\n")
        f["path"] = f"{d}/{'late/' if f['late'] else ''}{nm_}_{slug}.txt"
        files[f["path"]] = txt.encode()
    scanned = []
    if lv >= 5:                                              # two kept sections exist only as scans
        titles = [f["title"] for f in frags]
        ok = [f for f in frags if f["status"] == "final" and f["rev"] == 1 and titles.count(f["title"]) == 1]
        for f in rng.sample(ok, min(2, len(ok))):
            txt = files.pop(f["path"]).decode()
            f["path"] = f["path"][:-4] + ".png"
            files[f["path"]] = text_png(txt.rstrip("\n"))
            scanned.append(f["path"])
    doc_title = f"{prod} report {pick(rng, ['Q1', 'Q2', 'Q3', 'Q4'])} {rng.randint(2025, 2027)}"
    out = f"{d}/report.docx"

    def build(by_rev=True, replace=lv >= 3, statuses=("final",), renumber=True, in_titles=False, late=True):
        kept = [f for f in frags if f["status"] in statuses and (late or not f["late"])]
        if by_rev:
            best = {}
            for f in kept:
                if f["title"] not in best or f["rev"] > best[f["title"]]["rev"]:
                    best[f["title"]] = f
            kept = list(best.values())
        kept.sort(key=lambda f: f["order"])
        paras = [doc_title]
        for i, f in enumerate(kept, 1):
            title = f["title"].replace(code, prod) if in_titles else f["title"]
            paras.append(f"{i if renumber else f['order']}. {title}")
            paras += [b.replace(code, prod) if replace else b for b in f["body"]]
        return paras
    want = build()

    def sol(p):
        return office_write(out, docx_bytes(p), "docx")
    nm = [("drafts_included", sol(build(statuses=("final", "draft")))), ("order_numbers_kept", sol(build(renumber=False)))]
    if lv >= 2:
        nm.append(("old_revision_kept", sol(build(by_rev=False))))
        nm.append(("superseded_included", sol(build(statuses=("final", "superseded")))))
    if lv >= 3:
        nm.append(("codename_left", sol(build(replace=False))))
        nm.append(("title_renamed_too", sol(build(in_titles=True))))
    if lv >= 4 and build(late=False) != want:
        nm.append(("late_folder_ignored", sol(build(late=False))))
    if len(nm) < 3:                     # the verifier audit's floor of three; no randomness, so nothing else changes
        nm.append(("first_paragraph_left_out", sol(want[1:])))
    rules = ("use only the fragments whose status is final; put them in ascending order of their order: value; for each, "
             "one paragraph \"N. Title\" (N counting 1, 2, 3 ... in the document, not the order: value) followed by its "
             "body paragraphs exactly as written")
    if lv >= 2:
        rules += "; when two final fragments have the same title, use only the one with the higher rev:"
    if lv >= 3:
        rules += f"; in the body paragraphs (not in the section titles) write \"{prod}\" wherever \"{code}\" appears"
    if lv >= 4:
        rules += (f". The fragments are in {tilde(d)} and in its sub-folder late; front matter keys and the status value may "
                  "be written in any letter case")
    if scanned:
        rules += (". Some fragments exist only as scans (.png files of the same text: read them on screen; a long paragraph "
                  "wraps over several lines in the scan, and a blank line separates paragraphs); their text must be "
                  "copied exactly")
    instr = phrase(rng, [
        "The folder {d} holds report fragments: each .txt file starts with title:, order: and status: lines{rv}, then a "
        "line ---, then the body (paragraphs separated by blank lines). Write the Writer document {o} whose first paragraph "
        "is \"{t}\", then: {r}. Empty paragraphs are ignored; nothing else goes in the document.",
        "Assemble {o} from the fragments in {d} (each file: front matter lines title:, order:, status:{rv}, a --- line, "
        "then body paragraphs separated by blank lines). First paragraph: \"{t}\". Then {r}. Save it in Word format.",
        "Create the report {o} in LibreOffice Writer. Its first paragraph is \"{t}\". The sections come from the .txt "
        "fragments in {d} (front matter title:, order:, status:{rv}; then ---; then the body, blank lines between "
        "paragraphs): {r}."],
        d=tilde(d), o=tilde(out), t=doc_title, r=rules, rv=" (and a rev: line, the revision number)" if lv >= 2 else "")
    return Spec(family="hard_report_assemble", app="libreoffice_writer", instruction=instr, files=files,
                check={"kind": "docx_paragraphs", "path": out, "paragraphs": want}, oracle=sol(want), near_misses=nm,
                open_cmd=["nautilus", d], allow=[out], settle_s=3, multi_app=True,
                difficulty={"horizon": "long", "level": lv, "skills": ["front_matter", "selection", "ordering", "rule_retention"]},
                params={"dir": d, "level": lv, "code": code, "product": prod, "title": doc_title, "scanned": scanned,
                        "data": digest([sorted((k, sha256(v)) for k, v in files.items())])})


# ------------------------------------------------------------------------------------------------ inventory valuation

WAREHOUSES = CITIES


def inventory_valuation(rng, idx):
    lv = level_of(idx)
    tag = rng.randint(100, 999)
    d = pick(rng, BASES)
    whs = rng.sample(WAREHOUSES, rng.randint(3, 5))
    skus = [f"{p[:3].upper()}-{rng.randint(100, 999)}" for p in rng.sample(PRODUCTS, 20 if lv >= 5 else 10)]
    skus = sorted(set(skus))
    cost = {s: rng.randint(150, 9900) / 100 for s in skus}
    disc = set(rng.sample(skus, 2))
    missing = set(rng.sample([s for s in skus if s not in disc], 2)) if lv >= 2 else set()
    stock = []
    for _ in range(rng.randint(30, 36) if lv >= 5 else rng.randint(14, 20)):
        stock.append([pick(rng, skus), pick(rng, whs), rng.randint(1, 400)])
    if lv >= 2:
        for _ in range(2):
            stock.append([pick(rng, [s for s in skus if s not in disc and s not in missing]), pick(rng, whs), -rng.randint(1, 60)])
    for s in missing:
        if not any(r[0] == s for r in stock):
            stock.append([s, pick(rng, whs), rng.randint(1, 400)])
    rng.shuffle(stock)
    written = []
    for s, w, q in stock:
        if lv >= 3 and rng.random() < 0.35:
            s = pick(rng, [s.lower(), f" {s}", f"{s} ", s.lower() + " "])
        written.append([s, w, q])

    def value(skip_disc=True, skip_neg=lv >= 2, norm=True):
        tot = {}
        for s, w, q in written:
            k = s.strip().upper() if norm else s
            if skip_disc and k in disc:
                continue
            if skip_neg and q < 0:
                continue
            if k not in cost or k in missing:
                continue
            tot[w] = round(tot.get(w, 0.0) + q * cost[k], 2)
        return tot

    def val_rows(tot, total=True, order="desc"):
        ws = sorted(tot, key=lambda w: (-tot[w], w)) if order == "desc" else sorted(tot)
        rows = [["Warehouse", "Value"]] + [[w, round(tot[w], 2)] for w in ws]
        return rows + ([["Total", round(sum(tot.values()), 2)]] if total else [])
    tot = value()
    for w in whs:                                            # every warehouse has some counted stock
        if w not in tot:
            written.append([pick(rng, [s for s in skus if s not in disc and s not in missing]), w, rng.randint(1, 400)])
    tot = value()
    for _ in range(50):                                      # distinct values so the order is unambiguous
        if len(set(tot.values())) == len(tot):
            break
        written.append([pick(rng, [s for s in skus if s not in disc and s not in missing]), pick(rng, list(tot)), 1])
        tot = value()
    stock_rows = [["SKU", "Warehouse", "Qty"]] + written
    price_rows = [["SKU", "UnitCost"]] + [[s, cost[s]] for s in skus if s not in missing]
    disc_rows = [["SKU"]] + [[s] for s in sorted(disc)]
    scan = lv >= 4
    base_sheets = [("Stock", stock_rows)] + ([] if scan else [("Prices", price_rows)]) + [("Discontinued", disc_rows)]
    price_p = f"{d}/price_list_{tag}.png"
    xl = f"{d}/stock_{tag}.xlsx"
    miss_p = f"{d}/missing_prices_{tag}.txt"
    want = val_rows(tot)
    default = tuple(n for n, _ in base_sheets) + ("Valuation",)
    checks = [{"kind": "xlsx_sheetnames", "path": xl, "names": list(default)},
              {"kind": "xlsx_table", "path": xl, "sheet": "Valuation", "rows": want, "tol": 0.01},
              {"kind": "xlsx_table", "path": xl, "sheet": "Stock", "rows": stock_rows, "tol": 0.001}]
    if lv >= 2:
        checks.append({"kind": "text_file", "path": miss_p, "mode": "lines", "expected": sorted(missing)})

    def sol(rows, miss=True, names=default):
        sheets = dict(base_sheets + [("Valuation", rows)])
        acts = office_write(xl, xlsx_bytes([(n, sheets[n]) for n in names]), "xlsx")
        if lv >= 2 and miss:
            acts += _write(miss_p, ("\n".join(sorted(missing)) + "\n").encode())
        return acts
    cands = [("discontinued_counted", val_rows(value(skip_disc=False)), True, default),
             ("no_total", val_rows(tot, total=False), True, default), ("by_name", val_rows(tot, order="name"), True, default),
             ("valuation_first", want, True, ("Valuation",) + default[:-1])]
    if lv >= 2:
        cands += [("negatives_counted", val_rows(value(skip_neg=False)), True, default), ("missing_list_absent", want, False, default)]
    if lv >= 3:
        cands.append(("codes_not_normalised", val_rows(value(norm=False)), True, default))
    nm = [(k, sol(r, m, n)) for k, r, m, n in cands if (r, m, n) != (want, True, default)]
    rules = ("the value of a stock row is Qty times the SKU's UnitCost from the sheet Prices; leave out SKUs listed on the "
             "sheet Discontinued")
    if lv >= 2:
        rules += (f"; rows with a negative Qty are booking errors, leave them out; SKUs with no price in Prices are left out "
                  f"too, and their codes go in {tilde(miss_p)}, one per line, in upper case, sorted")
    if scan:
        rules = rules.replace("from the sheet Prices", f"from the supplier's price list {tilde(price_p)} (a scan: read it on screen)")
        rules = rules.replace("no price in Prices", "no price on that list")
    if lv >= 3:
        rules += "; SKU codes in Stock may differ in case or carry spaces (they are the same SKU), and a SKU may appear on several rows of the same warehouse"
    instr = phrase(rng, [
        "In the workbook {x}, add a sheet named Valuation after the existing ones, with the header Warehouse,Value "
        "and one row per warehouse with its total stock value, highest first, then a last row Total with the sum. Rules: "
        "{r}. Values to two decimals. Keep the other sheets as they are and save the workbook in the same place and format.",
        "Value the stock in {x}: {r}. Put the result on a new last sheet Valuation (columns Warehouse, Value; warehouses "
        "from highest value to lowest; then a row Total with the grand total). Do not change the existing sheets, "
        "and keep the file as .xlsx under the same name.",
        "Add a sheet Valuation at the end of {x} that lists every warehouse's stock value (header Warehouse,Value, largest "
        "value first, final row Total). {r}. Save {x} in xlsx format; the existing sheets stay unchanged."],
        x=tilde(xl), r=rules)
    return Spec(family="hard_inventory_valuation", app="libreoffice_calc", instruction=instr,
                files={xl: xlsx_bytes(base_sheets), **({price_p: table_png(f"Supplier price list {tag}", price_rows,
                                                                            "Unit costs in EUR.")} if scan else {})},
                check={"kind": "all", "checks": checks}, oracle=sol(want), near_misses=nm,
                open_cmd=["libreoffice", "--calc", xl], allow=[xl, miss_p], settle_s=8,
                difficulty={"horizon": "long", "level": lv, "skills": ["multi_sheet_join", "exclusions", "rule_retention"]},
                params={"xlsx": xl, "level": lv, "data": digest([stock_rows, price_rows, disc_rows])})


# ------------------------------------------------------------------------------------------------ log triage

COMPONENTS = ["auth", "billing", "search", "upload", "notify", "export", "gateway", "cache"]
MSGS = ["timeout talking to upstream", "connection reset", "bad response", "retry budget exhausted", "queue full",
        "invalid token", "slow query", "disk quota"]


def log_triage(rng, idx):
    lv = level_of(idx)
    tag = rng.randint(100, 999)
    root = f"{HOME}/projects/svc_{tag}"
    logs = f"{root}/logs"
    comps = rng.sample(COMPONENTS, 5) + ["healthcheck"]
    day = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    start_h = rng.randint(1, 18)
    w0, w1 = f"{day}T{start_h:02d}:00:00Z", f"{day}T{start_h + 3:02d}:00:00Z"
    used_ms, used_rid = set(), set()

    def rid():
        while True:
            r = "".join(pick(rng, "abcdef0123456789") for _ in range(8))
            if r not in used_rid:
                used_rid.add(r)
                return r

    def ms():
        while True:
            v = rng.randint(5, 9000)
            if v not in used_ms:
                used_ms.add(v)
                return v
    lines = {}                                             # file -> [(ts, level, comp, rid, ms)]
    names = ["app-1.log", "app-2.log", "worker.log"]
    for nm_ in names:
        ls = []
        for _ in range(rng.randint(18, 26)):
            h = rng.randint(max(0, start_h - 2), min(23, start_h + 4))
            ts = f"{day}T{h:02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}Z"
            lvl = rng.choices(["INFO", "WARN", "ERROR", "FATAL"] if lv >= 3 else ["INFO", "WARN", "ERROR"],
                              [5, 2, 4, 1] if lv >= 3 else [5, 2, 4])[0]
            ls.append([ts, lvl, pick(rng, comps), rid(), ms()])
        lines[f"{logs}/{nm_}"] = ls
    first = lines[f"{logs}/app-1.log"]
    first.append([w1, "ERROR", comps[0], rid(), ms()])     # exactly at the end: outside
    first.append([w0, "ERROR", comps[1], rid(), ms()])     # exactly at the start: inside
    if lv >= 3:                                            # one request logged twice by the same component
        r0 = rid()
        t = f"{day}T{start_h + 1:02d}:{rng.randint(0, 59):02d}:00Z"
        lines[f"{logs}/app-2.log"] += [[t, "ERROR", comps[2], r0, 2], [t, "FATAL", comps[2], r0, 3]]
    if lv >= 2:
        arch = []
        for _ in range(12):
            h = rng.randint(start_h, start_h + 2)
            arch.append([f"{day}T{h:02d}:{rng.randint(0, 59):02d}:00Z", "ERROR", pick(rng, comps[:5]), rid(), ms()])
        lines[f"{logs}/archive/app-1.old.log"] = arch
    if lv >= 4:                                            # a rotated, compressed log that still counts
        gz = []
        for _ in range(rng.randint(14, 20)):
            h = rng.randint(max(0, start_h - 1), min(23, start_h + 3))
            gz.append([f"{day}T{h:02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}Z",
                       rng.choices(["INFO", "ERROR", "FATAL"], [3, 4, 1])[0], pick(rng, comps), rid(), ms()])
        lines[f"{logs}/app-3.log.gz"] = gz
    for v in lines.values():
        v.sort(key=lambda r: r[0])

    def shown(p, ts):
        """worker.log writes local time (UTC+2) at level 4; everything else UTC."""
        if lv >= 4 and p.endswith("/worker.log"):
            t = datetime.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ") + datetime.timedelta(hours=2)
            return t.strftime("%Y-%m-%dT%H:%M:%S+02:00")
        return ts
    files = {}
    for p, v in lines.items():
        text = "".join(f"{shown(p, ts)} {lvl} [{c}] {pick(rng, MSGS)} req={r} ms={m}\n" for ts, lvl, c, r, m in v).encode()
        files[p] = gzip.compress(text, compresslevel=9, mtime=0) if p.endswith(".gz") else text

    excluded: list = []

    def summary(levels=("ERROR", "FATAL") if lv >= 3 else ("ERROR",), archive=False, end_incl=False, dedupe=lv >= 3,
                health=False, exclude=True):
        seen, counts, best = set(), {}, None
        for p, v in lines.items():
            if "/archive/" in p and not archive:
                continue
            for ts, lvl, c, r, m in v:
                if lvl not in levels or c == "healthcheck" and not health:
                    continue
                if not (w0 <= ts < w1 or (end_incl and ts == w1)):
                    continue
                if dedupe and (c, r) in seen:
                    continue
                if exclude and r in excluded:
                    continue
                seen.add((c, r))
                counts[c] = counts.get(c, 0) + 1
                if best is None or m > best[0]:
                    best = (m, r)
        rows = [["component", "errors"]] + [[c, counts[c]] for c in sorted(counts, key=lambda c: (-counts[c], c))]
        return rows, best[1]
    note_p = f"{root}/incident_note.png"
    if lv >= 5:                                              # test traffic, listed only on a scanned note
        counted = sorted({(m, r) for p, v in lines.items() if "/archive/" not in p for ts, lvl, c, r, m in v
                          if lvl in ("ERROR", "FATAL") and c != "healthcheck" and w0 <= ts < w1}, reverse=True)
        excluded = [counted[0][1]] + [r for _, r in rng.sample(counted[1:], min(5, len(counted) - 1))]
        files[note_p] = text_png(f"Incident note, {day}\n\nThe requests below were synthetic test traffic. Leave every "
                                 "log line with one of these request ids out of error reports:\n\n" + "\n".join(sorted(excluded)))
    rows, slow = summary()
    out_csv, out_txt = f"{root}/error_summary.csv", f"{root}/slowest.txt"
    check = {"kind": "all", "checks": [{"kind": "csv_table", "path": out_csv, "rows": rows},
                                       {"kind": "text_file", "path": out_txt, "mode": "exact_strip", "expected": slow}]}

    def sol(r, s):
        return _write(out_csv, csv_bytes(r)) + _write(out_txt, (s + "\n").encode())
    cands = [("end_inclusive", summary(end_incl=True)), ("healthcheck_kept", summary(health=True)),
             ("by_name", ([rows[0]] + sorted(rows[1:]), slow))]
    if lv >= 2:
        cands.append(("archive_read", summary(archive=True)))
    if lv >= 5:
        cands.append(("test_traffic_counted", summary(exclude=False)))
    if lv >= 3:
        cands.append(("fatal_ignored", summary(levels=("ERROR",))))
        cands.append(("not_deduplicated", summary(dedupe=False)))
    nm = [(k, sol(*v)) for k, v in cands if v != (rows, slow)]
    # at least three broken solutions (the verifier audit's floor), with no randomness: the task and the oracle stay as
    # they were, and a variant that already had three keeps its list
    other = slow[::-1] if slow[::-1] != slow else slow[1:] + slow[:1] + "0"
    bumped = [rows[0], [rows[1][0], rows[1][1] + 1]] + rows[2:] if len(rows) > 1 else rows + [["unknown", 1]]
    for k, acts in [("slowest_missing", _write(out_csv, csv_bytes(rows))), ("slowest_wrong", sol(rows, other)),
                    ("count_off_by_one", sol(bumped, slow))]:
        if len(nm) >= 3:
            break
        nm.append((k, acts))
    rules = (f"count the ERROR lines whose timestamp is from {w0} (included) to {w1} (excluded), per component (the name "
             f"in square brackets), leaving out the component healthcheck")
    if lv >= 2:
        rules += "; read only the .log files directly in the logs folder, not its sub-folders"
    if lv >= 3:
        rules += "; FATAL lines count as errors too; a request id (req=) that a component logged as an error more than once counts once for that component"
    if lv >= 4:
        rules += ("; the compressed .log.gz files directly in the logs folder count too; worker.log writes local time with a "
                  "+02:00 offset (two hours ahead of UTC), and the window above is in UTC")
    if lv >= 5:
        rules += f"; leave out every line whose request id is listed in the scanned note {tilde(note_p)} (an image: read it on screen)"
    instr = phrase(rng, [
        "Triage the service logs in {l}: {r}. Write {c} with the header component,errors, one row per component that has "
        "at least one, most errors first (ties by component name A to Z), and write in {t} only the req= id of the "
        "counted line with the largest ms= value.",
        "From the logs in {l}, {r}. Save the counts to {c} (header component,errors; highest count first, ties "
        "alphabetical; components with no errors left out) and put the request id (the req= value) of the slowest counted "
        "line, by ms=, alone in {t}.",
        "Produce an error summary of {l}. Rules: {r}. Output {c} with columns component,errors sorted by errors "
        "descending then component ascending, and {t} holding just the req= value of the counted error line with the "
        "highest ms=."], l=tilde(logs), r=rules, c=tilde(out_csv), t=tilde(out_txt))
    return Spec(family="hard_log_triage", app="files", instruction=instr, files=files, check=check,
                oracle=sol(rows, slow), near_misses=nm, open_cmd=["nautilus", logs], allow=[out_csv, out_txt],
                roots=[f"{HOME}/projects", f"{HOME}/Documents"], settle_s=3,
                difficulty={"horizon": "long", "level": lv, "skills": ["time_window", "aggregation", "rule_retention"]},
                params={"root": root, "level": lv, "window": [w0, w1], "data": digest(sorted((k, sha256(v)) for k, v in files.items()))})


FAMILIES = {"hard_reconcile": (reconcile, 96), "hard_contacts_merge": (contacts_merge, 96),
            "hard_report_assemble": (report_assemble, 96), "hard_inventory_valuation": (inventory_valuation, 96),
            "hard_log_triage": (log_triage, 96)}
