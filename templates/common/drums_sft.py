"""Supervised fine-tuning data for prime-rl's `sft` entrypoint, from two sources:

  episodes  passed episodes of a Drums training or evaluation run (prime-rl's trace stream,
            <run dir>/monitors/file/traces/stream/*.jsonl.zst), filtered by the checker: rejection sampling.
  upload    a JSONL file of OpenAI chat rows a customer uploads: {"messages": [...], "tools": [...]}, optionally with
            "message_loss_mask": one 0/1 per message (1 only on assistant messages), which prime-rl applies.

Both end as the same rows.jsonl, one conversation per line in OpenAI chat format (prime-rl SFT columns `messages` and
`tools`; the loss is on assistant messages only). Screenshots stay as data: URLs. An image that is not a data: URL is
refused (the trainer must never fetch a URL from a row).

    python drums_sft.py episodes --stream <dir> [<dir> ...] --out rows.jsonl [--exclude-tasks heldout.txt]
    python drums_sft.py upload   --file upload.jsonl --out rows.jsonl [--text-only]

An episode is kept when the checker passed it AND it is trustworthy: the trace finished without error, the Drums
verdict is valid and trusted (no audit flags), and its reward is at least --min-reward (1.0 by default). Older
screenshots are dropped the way the harness drops them (--keep-images, default 6) so a row looks like what the model
saw. Identical action sequences on the same task are kept once, and at most --max-per-task episodes per task, so one
easy task does not dominate. Held-out tasks given with --exclude-tasks never enter a row.

Standard library only, plus `zstandard` for the trace chunks (in the trainer image).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

ROLES = {"system", "user", "assistant", "tool"}
ROW_MAX_BYTES = 32 * 1024 * 1024
MAX_MESSAGES = 400
IMAGE_PLACEHOLDER = "(an earlier screenshot, not shown)"


class RowError(ValueError):
    pass


# ---- reading the trace stream ------------------------------------------------------------------------------------

def stream_records(stream_dir: Path) -> Iterator[dict]:
    """Every record of a prime-rl trace stream directory, chunk by chunk, stopping at a torn last line."""
    import zstandard  # in the trainer image

    for chunk in sorted(stream_dir.glob("*.jsonl.zst")):
        with open(chunk, "rb") as fh:
            reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
            for line in reader:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    break


def trace_verdict(t: dict, min_reward: float) -> str | None:
    """None when the trace is a passed, trustworthy episode; otherwise why it is not kept."""
    if not t.get("ok", False) or t.get("has_error") or t.get("errors"):
        return "error"
    if t.get("is_timeout") or t.get("is_truncated"):
        return "truncated"
    d = (t.get("info") or {}).get("drums") or {}
    if not d.get("valid", False) or d.get("verdict") != "valid":
        return "invalid"
    if not d.get("trusted", False) or d.get("audit_flags"):
        return "untrusted"
    if float(t.get("reward") or 0.0) < min_reward:
        return "failed"
    return None


def _tool_call(c: dict) -> dict:
    """A tool call in OpenAI's shape, from either OpenAI's or verifiers' flat shape."""
    if "function" in c and isinstance(c["function"], dict):
        f = c["function"]
        name, args = f.get("name"), f.get("arguments")
    else:
        name, args = c.get("name"), c.get("arguments")
    if not isinstance(name, str) or not name:
        raise RowError("a tool call has no name")
    if not isinstance(args, str):
        args = json.dumps(args if args is not None else {})
    return {"id": str(c.get("id") or ""), "type": "function", "function": {"name": name, "arguments": args}}


def _tool_schema(t: dict) -> dict:
    if t.get("type") == "function" and isinstance(t.get("function"), dict):
        return t
    keep = {k: t[k] for k in ("name", "description", "parameters") if k in t}
    return {"type": "function", "function": keep}


def trace_row(t: dict, keep_images: int) -> dict:
    """One trace as a chat row: the messages of its nodes in order, older screenshots dropped."""
    msgs = []
    for n in t.get("nodes") or []:
        m = dict(n.get("message") or {})
        if m.get("tool_calls"):
            m["tool_calls"] = [_tool_call(c) for c in m["tool_calls"]]
        msgs.append(m)
    row = {"messages": window_images(msgs, keep_images)}
    tools = t.get("tools") or []
    if tools:
        row["tools"] = [_tool_schema(x) for x in tools]
    return row


def window_images(msgs: list[dict], keep: int) -> list[dict]:
    """Keep the last `keep` images; an older image part becomes a short text part (0 keeps none)."""
    where = [(i, j) for i, m in enumerate(msgs) if isinstance(m.get("content"), list)
             for j, p in enumerate(m["content"]) if isinstance(p, dict) and p.get("type") == "image_url"]
    drop = set(where[: max(0, len(where) - keep)])
    if not drop:
        return msgs
    out = []
    for i, m in enumerate(msgs):
        if isinstance(m.get("content"), list):
            m = {**m, "content": [({"type": "text", "text": IMAGE_PLACEHOLDER} if (i, j) in drop else p)
                                  for j, p in enumerate(m["content"])]}
        out.append(m)
    return out


def action_key(t: dict) -> str:
    calls = [(c.get("name") or (c.get("function") or {}).get("name"), c.get("arguments") or (c.get("function") or {}).get("arguments"))
             for n in t.get("nodes") or [] for c in ((n.get("message") or {}).get("tool_calls") or [])]
    return hashlib.sha256(json.dumps(calls, sort_keys=True, default=str).encode()).hexdigest()


def task_id(t: dict) -> str:
    d = (t.get("task") or {}).get("data") or {}
    return str(d.get("id") or (t.get("info") or {}).get("drums", {}).get("task") or "")


def episodes(records: Iterable[dict], *, min_reward: float = 1.0, keep_images: int = 6, max_per_task: int = 64,
             exclude: frozenset[str] = frozenset()) -> tuple[list[dict], dict]:
    """Passed, trustworthy, de-duplicated episodes as rows, and the counts of what was dropped and why."""
    stats: dict = defaultdict(int)
    seen: set[tuple[str, str]] = set()
    per_task: dict[str, int] = defaultdict(int)
    rows = []
    for rec in records:
        for t in rec.get("traces") or []:
            stats["seen"] += 1
            tid = task_id(t)
            if tid in exclude:
                stats["held_out"] += 1
                continue
            why = trace_verdict(t, min_reward)
            if why:
                stats[why] += 1
                continue
            k = (tid, action_key(t))
            if k in seen:
                stats["duplicate"] += 1
                continue
            if per_task[tid] >= max_per_task:
                stats["over_task_cap"] += 1
                continue
            row = trace_row(t, keep_images)
            validate_row(row)
            seen.add(k)
            per_task[tid] += 1
            rows.append(row)
            stats["kept"] += 1
    stats["tasks"] = len(per_task)
    return rows, dict(stats)


# ---- an uploaded file ---------------------------------------------------------------------------------------------

def validate_row(row: dict, text_only: bool = False) -> bool:
    """Raises RowError for a row prime-rl SFT cannot train on (or should not); returns whether it has images."""
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        raise RowError('each line needs "messages": a list of chat messages')
    msgs = row["messages"]
    if not 1 <= len(msgs) <= MAX_MESSAGES:
        raise RowError(f"a row has 1 to {MAX_MESSAGES} messages")
    images = False
    assistant = False
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise RowError("each message needs a role: system, user, assistant or tool")
        c = m.get("content")
        if m["role"] == "assistant":
            if c in (None, "") and not m.get("tool_calls"):
                raise RowError("an assistant message needs content or tool_calls")
            assistant = True
            for tc in m.get("tool_calls") or []:
                _tool_call(tc)
        if isinstance(c, list):
            for p in c:
                if not isinstance(p, dict) or p.get("type") not in ("text", "image_url"):
                    raise RowError("a content part is text or image_url")
                if p["type"] == "image_url":
                    url = (p.get("image_url") or {}).get("url") if isinstance(p.get("image_url"), dict) else p.get("image_url")
                    if not isinstance(url, str) or not url.startswith("data:image/"):
                        raise RowError("images must be inline data:image/... URLs; Drums never fetches a URL from a row")
                    images = True
        elif c is not None and not isinstance(c, str):
            raise RowError("content is a string or a list of parts")
    if not assistant:
        raise RowError("a row needs at least one assistant message (the loss is on assistant messages)")
    if images and text_only:
        raise RowError("this row has images, and the base model is text-only")
    mask = row.get("message_loss_mask")
    if mask is not None:
        if not isinstance(mask, list) or len(mask) != len(msgs) or any(v not in (0, 1) or isinstance(v, float) for v in mask):
            raise RowError('"message_loss_mask" is a list of 0/1 (or true/false), one per message')
        if not any(mask):
            raise RowError('"message_loss_mask" leaves no message to learn from')
        if any(v and m["role"] != "assistant" for v, m in zip(mask, msgs)):
            raise RowError('"message_loss_mask" marks only assistant messages (the loss is on assistant messages)')
    tools = row.get("tools")
    if isinstance(tools, str):
        # the form prime-rl SFT reads (a JSON string column), as canonical_row writes it: accepted as given
        try:
            tools = row["tools"] = json.loads(tools)
        except json.JSONDecodeError:
            raise RowError('"tools" as a string must be a JSON list of function schemas') from None
    if tools is not None:
        if not isinstance(tools, list):
            raise RowError('"tools" is a list of function schemas')
        for t in tools:
            if not isinstance(t, dict) or (t.get("type") == "function" and not isinstance(t.get("function"), dict)):
                raise RowError("each tool is an OpenAI function schema")
    return images


def upload_rows(lines: Iterable[str], text_only: bool = False) -> tuple[list[dict], dict]:
    rows, stats = [], {"lines": 0, "images": 0}
    for n, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        stats["lines"] += 1
        if len(line) > ROW_MAX_BYTES:
            raise RowError(f"line {n}: a row is at most {ROW_MAX_BYTES // (1024 * 1024)} MiB")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise RowError(f"line {n}: not JSON ({e.msg})") from None
        try:
            has_img = validate_row(row, text_only)
        except RowError as e:
            raise RowError(f"line {n}: {e}") from None
        if row.get("tools"):
            row["tools"] = [_tool_schema(t) for t in row["tools"]]
        for m in row["messages"]:
            if m.get("tool_calls"):
                m["tool_calls"] = [_tool_call(c) for c in m["tool_calls"]]
        stats["images"] += int(has_img)
        rows.append({k: row[k] for k in ("messages", "tools", "message_loss_mask") if k in row})
    if not rows:
        raise RowError("the file has no rows")
    return rows, stats


def canonical_row(row: dict) -> dict:
    """The one shape every written row has, so `datasets` infers one Arrow schema for the whole file: every content is
    a list of parts (a string becomes one text part, a missing content an empty list), and `tools` is a JSON string
    (prime-rl SFT decodes a string column). Without this a file mixing string and list contents does not load."""
    msgs = []
    for m in row["messages"]:
        c = m.get("content")
        parts = [{"type": "text", "text": c}] if isinstance(c, str) else list(c or [])
        parts = [{"type": "image_url", "image_url": {"url": p["image_url"] if isinstance(p["image_url"], str) else p["image_url"]["url"]}}
                 if p.get("type") == "image_url" else {"type": "text", "text": str(p.get("text") or "")} for p in parts]
        out = {"role": m["role"], "content": parts}
        if m.get("tool_calls"):
            out["tool_calls"] = [_tool_call(c) for c in m["tool_calls"]]
        if m.get("tool_call_id"):
            out["tool_call_id"] = str(m["tool_call_id"])
        if m.get("name"):
            out["name"] = str(m["name"])
        msgs.append(out)
    out = {"messages": msgs, "tools": json.dumps(row.get("tools") or [])}
    if row.get("message_loss_mask") is not None:
        # prime-rl's SFT column of that name (default): 0 leaves a message out of the loss, so a turn seen again as the
        # history of a later row is trained once, in its own row
        out["message_loss_mask"] = [int(bool(v)) for v in row["message_loss_mask"]]
    return out


def write_rows(rows: list[dict], out: Path) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            line = json.dumps(canonical_row(r), ensure_ascii=False, separators=(",", ":")) + "\n"
            h.update(line.encode())
            fh.write(line)
    return {"rows": len(rows), "bytes": out.stat().st_size, "sha256": h.hexdigest()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("episodes")
    e.add_argument("--stream", nargs="+", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--min-reward", type=float, default=1.0)
    e.add_argument("--keep-images", type=int, default=6)
    e.add_argument("--max-per-task", type=int, default=64)
    e.add_argument("--exclude-tasks", type=Path)
    u = sub.add_parser("upload")
    u.add_argument("--file", required=True, type=Path)
    u.add_argument("--out", required=True, type=Path)
    u.add_argument("--text-only", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "episodes":
            exclude = frozenset(a.exclude_tasks.read_text().split()) if a.exclude_tasks else frozenset()
            recs = (r for d in a.stream for r in stream_records(d))
            rows, stats = episodes(recs, min_reward=a.min_reward, keep_images=a.keep_images,
                                   max_per_task=a.max_per_task, exclude=exclude)
            if not rows:
                raise RowError(f"no episode passed the checker ({stats})")
        else:
            with open(a.file, encoding="utf-8") as fh:
                rows, stats = upload_rows(fh, text_only=a.text_only)
    except RowError as err:
        print(json.dumps({"ok": False, "error": str(err)}))
        return 2
    print(json.dumps({"ok": True, **write_rows(rows, a.out), "stats": stats}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
