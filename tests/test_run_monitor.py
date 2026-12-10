"""drums_rl's run monitor records: the launcher's records (drums services/trainer monitor.py) for runs on your own
compute: batches of at most 200, nothing sent twice, a 404 turns it off, a 400 is logged once, held-out never sent,
every field within the contract (packages/contracts monitor.ts)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("drums_rl", HERE.parent / "templates" / "common" / "drums_rl.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def row(i: int, **over) -> dict:
    return {"t": 1000.0 + i, "episode_id": f"ep{i:05d}", "task": f"task-{i % 7}", "env": "c-1", "valid": True,
            "verdict": "pass" if i % 2 else "fail", "failed_gates": [], "score": 1.0, "audit_flags": [], "trusted": True,
            "reward": float(i % 2), "errors": [], "turns": 4, "actions": 3, "stop": "done", "agent_s": 12.5,
            "transcript": [{"tool": "computer_click", "args": {"x": 1, "y": 2}, "status": "ok", "latency_s": 0.4}], **over}


class Poster:
    def __init__(self, codes=None):
        self.bodies: list[dict] = []
        self.codes = list(codes or [])

    def __call__(self, body):
        self.bodies.append(json.loads(json.dumps(body)))
        return (self.codes.pop(0) if self.codes else 200), {"message": "bad"}


def sender(tmp_path, rows, codes=None):
    rec = tmp_path / "drums-record.jsonl"
    rec.write_text("".join(json.dumps(r) + "\n" for r in rows))
    post = Poster(codes)
    return R.MonitorSender(post, rec, tmp_path, tmp_path / "monitor-sent.json"), post, rec


def test_batches_of_200_and_steps_once(tmp_path):
    s, post, _ = sender(tmp_path, [row(i) for i in range(450)])
    trained = {1: {"reward_mean": 0.25}, 2: {"reward_mean": 0.5}}
    assert s.send(trained) == "ok"
    assert [len(b["episodes"]) for b in post.bodies] == [200, 200, 50]
    assert [len(b["steps"]) for b in post.bodies] == [2, 0, 0]
    assert post.bodies[0]["steps"][0]["step"] == 1 and post.bodies[0]["steps"][0]["train_reward"] == 0.25
    ep = post.bodies[0]["episodes"][0]
    assert ep["split"] == "train" and ep["policy_step"] == 2 and ep["task"] == "task-0"
    # nothing new: nothing sent
    assert s.send(trained) == "ok" and len(post.bodies) == 3


def test_dedupe_survives_a_new_sender_and_new_rows_take_the_newest_step(tmp_path):
    s, post, rec = sender(tmp_path, [row(i) for i in range(3)])
    s.send({})
    assert [e["policy_step"] for e in post.bodies[0]["episodes"]] == [0, 0, 0]
    with open(rec, "a") as f:
        f.write(json.dumps(row(3)) + "\n")
    again = R.MonitorSender(post, rec, tmp_path, tmp_path / "monitor-sent.json")   # a resumed attempt
    again.send({1: {"reward_mean": 0.1}})
    last = post.bodies[-1]
    assert [e["episode_id"] for e in last["episodes"]] == ["ep00003"] and last["episodes"][0]["policy_step"] == 1
    assert [r["step"] for r in last["steps"]] == [1]


def test_a_404_turns_it_off_quietly(tmp_path):
    s, post, _ = sender(tmp_path, [row(1)], codes=[404])
    assert s.send({}) == "off"
    assert s.send({}) == "off" and len(post.bodies) == 1


def test_a_400_is_logged_once_and_not_retried(tmp_path, capsys):
    s, post, rec = sender(tmp_path, [row(1)], codes=[400, 400])
    assert s.send({}) == "refused"
    assert s.send({}) == "ok" and len(post.bodies) == 1        # the refused batch counts as sent
    with open(rec, "a") as f:
        f.write(json.dumps(row(2)) + "\n")
    assert s.send({}) == "refused"
    assert capsys.readouterr().out.count("refused records") == 1


def test_any_other_failure_is_tried_again_and_never_raises(tmp_path):
    s, post, _ = sender(tmp_path, [row(1)], codes=[0, 503])
    assert s.send({}) == "retry" and s.send({}) == "retry"
    assert s.send({}) == "ok" and len(post.bodies) == 3
    broken = R.MonitorSender(lambda body: 1 / 0, tmp_path / "drums-record.jsonl", tmp_path, tmp_path / "x.json")
    assert broken.send({}) == "retry"


def test_held_out_and_unusable_lines_are_never_sent(tmp_path):
    rows = [row(1, split="held_out"), row(2, episode_id="bad id with spaces"), row(3, task=""),
            {"t": 1.0, "episode_id": "ep9", "task": "t", "cleanup_failed": "close"}, row(4)]
    s, post, _ = sender(tmp_path, rows)
    s.send({})
    assert [e["episode_id"] for e in post.bodies[0]["episodes"]] == ["ep00004"]
    assert R.monitor_episode(row(5), "held_out", 0) is None and R.monitor_episode(row(5), "eval", 0) is None


def test_every_field_within_the_contract(tmp_path):
    long = "x" * 9000
    r = row(1, task=long, verdict=long, checker_error=long, stop=long, errors=[long] * 80, failed_gates=[long] * 30,
            audit_flags=[long] * 30, turns=10**6, reward=1e9,
            transcript=[{"tool": long, "args": {"k": long}, "status": long, "text": long, "latency_s": 1e9,
                         "adapted": [long] * 20}] * 300 + [{"no": "tool"}])
    ep = R.monitor_episode(r, "train", 3)
    assert len(ep["task"]) == 200 and len(ep["verdict"]) == 40 and len(ep["checker_error"]) == 500 and len(ep["stop"]) == 40
    assert len(ep["errors"]) == 50 and all(len(e) <= 500 for e in ep["errors"])
    assert len(ep["failed_gates"]) == 20 and all(len(g) <= 80 for g in ep["failed_gates"]) and len(ep["audit_flags"]) == 20
    assert "turns" not in ep and "reward" not in ep          # outside the contract's range: left out, not clipped
    assert len(ep["transcript"]) == 200
    t = ep["transcript"][0]
    assert len(t["tool"]) == 80 and isinstance(t["args"], str) and len(t["args"]) == 2000
    assert len(t["status"]) == 40 and len(t["text"]) == 4000 and "latency_s" not in t and len(t["adapted"]) == 10
    assert R.MONITOR_EPISODE_ID.match("a" * 80) and not R.MONITOR_EPISODE_ID.match("a" * 81)


def test_off_for_the_managed_recipe_and_by_switch(monkeypatch):
    assert R.monitor_records_on({"run": {"recipe": "common/prime-rl-drums.toml"}})
    assert not R.monitor_records_on({"run": {"recipe": "common/prime-rl-managed.toml"}})
    monkeypatch.setenv("DRUMS_MONITOR_RECORDS", "off")
    assert not R.monitor_records_on({"run": {"recipe": "common/prime-rl-drums.toml"}})


def test_the_reporter_wires_the_route_and_key(tmp_path, monkeypatch):
    monkeypatch.setenv("DRUMS_CONSOLE_TOKEN", "k")
    monkeypatch.delenv("DRUMS_MONITOR_RECORDS", raising=False)
    calls = []
    monkeypatch.setattr(R, "http_json", lambda m, url, tok, body, key=None, timeout=30: calls.append((m, url, tok)) or (200, {}))
    cfg = {"drums": {"training_run_id": "run-1", "console_api": "https://c.example/api/w/ws/projects/p", "episode_videos": False},
           "run": {"name": "train", "recipe": "common/prime-rl-drums.toml", "max_steps": 2}, "tasks": {"desktops": 2},
           "model": {"repo": "m"}}
    rec = tmp_path / "drums-record.jsonl"
    rec.write_text(json.dumps(row(1)) + "\n")
    rep = R.Reporter(cfg, tmp_path, rec)
    assert rep.report_monitor() == "ok"
    assert calls == [("POST", "https://c.example/api/w/ws/projects/p/training-runs/run-1/monitor/records", "k")]
