"""templates/common/drums_sft.py: rows for supervised fine-tuning from passed episodes and from uploads."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("drums_sft", HERE.parent / "templates" / "common" / "drums_sft.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

IMG = "data:image/png;base64,iVBORw0KGgo="


def trace(task="t1", reward=1.0, valid=True, trusted=True, ok=True, calls=("click",), images=2, flags=()):
    nodes = [{"message": {"role": "system", "content": "You use a desktop."}},
             {"message": {"role": "user", "content": [{"type": "text", "text": "Task"}, {"type": "image_url", "image_url": {"url": IMG}}]}}]
    for i, c in enumerate(calls):
        nodes.append({"message": {"role": "assistant", "tool_calls": [{"id": f"c{i}", "type": "function", "name": f"computer_{c}", "arguments": '{"x": 1}'}]}})
        content = [{"type": "text", "text": "done"}] + ([{"type": "image_url", "image_url": {"url": IMG}}] if i < images - 1 else [])
        nodes.append({"message": {"role": "tool", "tool_call_id": f"c{i}", "name": f"computer_{c}", "content": content}})
    nodes.append({"message": {"role": "assistant", "content": "DONE"}})
    return {"ok": ok, "has_error": False, "errors": [], "is_timeout": False, "is_truncated": False, "reward": reward,
            "task": {"data": {"id": task}}, "tools": [{"type": "function", "name": "computer_click", "parameters": {"type": "object"}}],
            "nodes": nodes,
            "info": {"drums": {"valid": valid, "verdict": "valid" if valid else "invalid", "trusted": trusted, "audit_flags": list(flags)}}}


def rec(*traces):
    return {"traces": list(traces)}


def test_keeps_only_passed_trustworthy_episodes():
    rows, st = S.episodes([rec(trace(), trace(task="t2", reward=0.0), trace(task="t3", valid=False),
                               trace(task="t4", trusted=False), trace(task="t5", ok=False), trace(task="t6", flags=["scope"]))])
    assert len(rows) == 1 and st["kept"] == 1
    assert st["failed"] == 1 and st["invalid"] == 1 and st["untrusted"] == 2 and st["error"] == 1


def test_rows_are_openai_chat_with_tool_calls_and_tools():
    rows, _ = S.episodes([rec(trace())])
    m = rows[0]["messages"]
    tc = next(x for x in m if x.get("tool_calls"))["tool_calls"][0]
    assert tc == {"id": "c0", "type": "function", "function": {"name": "computer_click", "arguments": '{"x": 1}'}}
    assert rows[0]["tools"][0]["function"]["name"] == "computer_click"


def test_duplicates_task_cap_and_held_out():
    rows, st = S.episodes([rec(trace(), trace(), trace(calls=("type",)), trace(calls=("key",)), trace(task="secret"))],
                          max_per_task=2, exclude=frozenset({"secret"}))
    assert len(rows) == 2
    assert st["duplicate"] == 1 and st["over_task_cap"] == 1 and st["held_out"] == 1


def test_older_screenshots_are_dropped_like_the_harness():
    rows, _ = S.episodes([rec(trace(calls=("a", "b", "c", "d"), images=5))], keep_images=2)
    parts = [p for m in rows[0]["messages"] if isinstance(m.get("content"), list) for p in m["content"]]
    assert sum(p["type"] == "image_url" for p in parts) == 2
    assert sum(p.get("text") == S.IMAGE_PLACEHOLDER for p in parts) == 3
    # the last images are the ones kept
    last = [p for p in parts if p["type"] == "image_url" or p.get("text") == S.IMAGE_PLACEHOLDER]
    assert [p["type"] for p in last[-2:]] == ["image_url", "image_url"]


def test_upload_accepts_chat_rows_and_normalises_tool_calls():
    lines = [json.dumps({"messages": [{"role": "user", "content": "hi"},
                                      {"role": "assistant", "tool_calls": [{"id": "1", "name": "f", "arguments": {"a": 1}}]},
                                      {"role": "tool", "tool_call_id": "1", "content": "ok"},
                                      {"role": "assistant", "content": "done"}],
                         "tools": [{"name": "f", "parameters": {"type": "object"}}]}), ""]
    rows, st = S.upload_rows(lines)
    assert st["lines"] == 1
    assert rows[0]["messages"][1]["tool_calls"][0]["function"] == {"name": "f", "arguments": '{"a": 1}'}
    assert rows[0]["tools"][0] == {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}


@pytest.mark.parametrize("row,msg", [
    ({"messages": [{"role": "user", "content": "hi"}]}, "at least one assistant"),
    ({"messages": [{"role": "robot", "content": "hi"}]}, "role"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]},
                   {"role": "assistant", "content": "a"}]}, "data:image"),
    ({"messages": [{"role": "assistant", "content": None}]}, "content or tool_calls"),
    ({"msgs": []}, "messages"),
])
def test_upload_refuses_bad_rows(row, msg):
    with pytest.raises(S.RowError, match=msg):
        S.upload_rows([json.dumps(row)])


def test_upload_refuses_images_for_a_text_only_base_and_non_json():
    row = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMG}}]}, {"role": "assistant", "content": "a"}]}
    with pytest.raises(S.RowError, match="text-only"):
        S.upload_rows([json.dumps(row)], text_only=True)
    with pytest.raises(S.RowError, match="line 1: not JSON"):
        S.upload_rows(["{nope"])
    with pytest.raises(S.RowError, match="no rows"):
        S.upload_rows(["", "  "])


def test_stream_records_reads_zstd_chunks_and_stops_at_a_torn_line(tmp_path):
    zstandard = pytest.importorskip("zstandard")
    body = (json.dumps(rec(trace())) + "\n" + json.dumps(rec(trace(task="t9"))) + "\n" + '{"torn').encode()
    (tmp_path / "00000.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(body))
    got = list(S.stream_records(tmp_path))
    assert len(got) == 2


def test_cli_writes_rows_with_digest(tmp_path):
    f = tmp_path / "u.jsonl"
    f.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) + "\n")
    out = tmp_path / "rows.jsonl"
    buf = io.StringIO()
    import contextlib
    with contextlib.redirect_stdout(buf):
        assert S.main(["upload", "--file", str(f), "--out", str(out)]) == 0
    res = json.loads(buf.getvalue())
    assert res["ok"] and res["rows"] == 1 and len(res["sha256"]) == 64 and out.exists()


def test_written_rows_have_one_schema_for_datasets(tmp_path):
    rows, _ = S.episodes([rec(trace(), trace(task="t2", calls=("type", "key")))])
    rows += S.upload_rows([json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]})])[0]
    out = tmp_path / "rows.jsonl"
    S.write_rows(rows, out)
    for line in out.read_text().splitlines():
        r = json.loads(line)
        assert isinstance(r["tools"], str)
        assert all(isinstance(m["content"], list) for m in r["messages"])
    datasets = pytest.importorskip("datasets")
    ds = datasets.load_dataset(str(tmp_path), split="train")
    assert len(ds) == 3


TURNS = [{"role": "system", "content": "s"}, {"role": "user", "content": "go"},
         {"role": "assistant", "tool_calls": [{"id": "1", "name": "f", "arguments": {"a": 1}}]},
         {"role": "tool", "tool_call_id": "1", "content": "ok"}, {"role": "assistant", "content": "Done."}]


def test_message_loss_mask_is_kept_to_the_written_row(tmp_path):
    """Per-turn rows repeat earlier turns as history: the mask keeps each turn trained once (prime-rl applies it)."""
    rows, _ = S.upload_rows([json.dumps({"messages": TURNS, "tools": [], "message_loss_mask": [0, 0, False, 0, True]})])
    assert rows[0]["message_loss_mask"] == [0, 0, False, 0, True]
    S.write_rows(rows, tmp_path / "rows.jsonl")
    out = json.loads((tmp_path / "rows.jsonl").read_text())
    assert out["message_loss_mask"] == [0, 0, 0, 0, 1]
    S.write_rows(S.upload_rows([json.dumps({"messages": TURNS})])[0], tmp_path / "plain.jsonl")
    assert "message_loss_mask" not in json.loads((tmp_path / "plain.jsonl").read_text())   # no mask: as before


@pytest.mark.parametrize("mask,msg", [
    ([0, 0, 1], "one per message"),
    ([0, 0, 0, 0, 2], "one per message"),
    ([0, 0, 0.5, 0, 1], "one per message"),
    ([0, 0, 0, 0, 0], "no message to learn from"),
    ([0, 1, 0, 0, 1], "only assistant messages"),
])
def test_message_loss_mask_is_checked(mask, msg):
    with pytest.raises(S.RowError, match=msg):
        S.upload_rows([json.dumps({"messages": TURNS, "message_loss_mask": mask})])


def test_tools_as_the_certified_json_string_is_accepted(tmp_path):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    rows, _ = S.upload_rows([json.dumps({"messages": TURNS, "tools": json.dumps(tools)})])
    S.write_rows(rows, tmp_path / "rows.jsonl")
    assert json.loads(json.loads((tmp_path / "rows.jsonl").read_text())["tools"]) == tools
    with pytest.raises(S.RowError, match="JSON list"):
        S.upload_rows([json.dumps({"messages": TURNS, "tools": "{nope"})])
