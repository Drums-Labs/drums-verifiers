"""drums_rl: [run] method = sft and [run] adapter = lora render valid prime-rl configs; the defaults stay the D1 recipe."""
from __future__ import annotations

import importlib.util
import json
import os
import tomllib
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TEMPLATES = HERE.parent / "templates"
spec = importlib.util.spec_from_file_location("drums_rl", TEMPLATES / "common" / "drums_rl.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
lspec = importlib.util.spec_from_file_location("drums_lora_export", TEMPLATES / "common" / "drums_lora_export.py")
L = importlib.util.module_from_spec(lspec)
lspec.loader.exec_module(L)


def config(tmp_path, run_extra: str = "", extra: str = "") -> dict:
    text = (TEMPLATES / "rl-config.toml").read_text()
    text = text.replace('[run]\n', f'[run]\n{run_extra}\n', 1) + "\n" + extra
    p = tmp_path / "rl-config.toml"
    p.write_text(text)
    (tmp_path / "common").symlink_to(TEMPLATES / "common")
    return R.load_config(p)


@pytest.fixture
def env(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    split = runs / "tasks" / "train"
    split.mkdir(parents=True)
    rows = [{"id": f"t{i}", "prompt": [], "info": {}} for i in range(3)]
    (split / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("DRUMS_RL_RUNS", str(runs))
    return tmp_path, split, [r["id"] for r in rows]


def test_defaults_are_rl_full(tmp_path):
    c = config(tmp_path)
    assert c["run"]["method"] == "rl" and c["run"]["adapter"] == "full"


def test_lora_rl_switches_broadcast_lr_and_vllm(env):
    tmp, split, ids = env
    c = config(tmp, 'adapter = "lora"', "[lora]\nrank = 32\nalpha = 64.0\nlr = 4e-5\n")
    R.explode_tasks(split, tmp / "json")
    t = tomllib.loads(R.render_train(c, ids, tmp / "json"))
    assert t["weight_broadcast"]["type"] == "filesystem"
    assert t["trainer"]["optim"]["lr"] == 4e-5
    assert t["trainer"]["model"]["lora"] == {"rank": 32, "alpha": 64.0}
    assert t["inference"]["vllm"]["enable_lora"] is True and t["inference"]["vllm"]["max_lora_rank"] == 32


def test_full_rl_is_unchanged_by_the_lora_code(env):
    tmp, split, ids = env
    c = config(tmp)
    R.explode_tasks(split, tmp / "json")
    t = tomllib.loads(R.render_train(c, ids, tmp / "json"))
    assert t["weight_broadcast"]["type"] == "nccl" and "lora" not in t["trainer"]["model"]
    assert "enable_lora" not in t["inference"]["vllm"] and t["trainer"]["optim"]["lr"] == 3e-6


def test_sft_renders_a_vision_recipe(env):
    tmp, _, _ = env
    c = config(tmp, 'method = "sft"', '[sft]\ndata = "sft/abc"\nbatch_size = 8\nlr = 2e-5\n')
    t = tomllib.loads(R.render_sft(c))
    assert t["data"]["name"].endswith("runs/sft/abc") and t["data"]["batch_size"] == 8 and t["data"]["micro_batch_size"] == 1
    assert t["model"]["name"] == "Qwen/Qwen3.5-27B" and t["model"]["vlm"] == {"freeze_vision_encoder": True}
    assert t["optim"]["lr"] == 2e-5 and t["deployment"]["num_train_gpus"] == 8 and t["deployment"]["num_infer_gpus"] == 0
    assert t["data"]["loss_mask"] == {"assistant": True, "tool": False}


def test_sft_lora_text_only(env):
    tmp, _, _ = env
    c = config(tmp, 'method = "sft"\nadapter = "lora"', '[sft]\nvision = false\nrenderer = "qwen3"\n[lora]\nrank = 8\nlr = 1e-4\n')
    t = tomllib.loads(R.render_sft(c))
    assert "vlm" not in t["model"] and t["model"]["lora"]["rank"] == 8 and t["optim"]["lr"] == 1e-4
    assert t["renderer"]["name"] == "qwen3"


@pytest.mark.parametrize("line,msg", [('method = "dpo"', "method"), ('adapter = "qlora"', "adapter")])
def test_bad_method_or_adapter_is_refused(tmp_path, line, msg):
    with pytest.raises(ValueError, match=msg):
        config(tmp_path, line)


def test_lora_export_names_match_the_weight_broadcast():
    keys = ["app.model.model.language_model.layers.0.self_attn.q_proj.lora_A",
            "app.model.model.language_model.layers.0.self_attn.q_proj.lora_B",
            "app.model.model.language_model.layers.0.self_attn.q_proj.base_layer.weight",
            "optimizer.state.x.lora_A", "app.model.lm_head.weight"]
    assert L.adapter_keys(keys) == {
        keys[0]: "model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
        keys[1]: "model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
    }
    cfg = L.adapter_config("Qwen/Qwen3.5-4B", 16, 32.0, ["q_proj"])
    assert cfg["peft_type"] == "LORA" and cfg["r"] == 16 and cfg["base_model_name_or_path"] == "Qwen/Qwen3.5-4B"


def test_lora_export_writes_the_adapter_then_the_merged_model(env, monkeypatch):
    tmp, _, _ = env
    cfg = config(tmp, 'adapter = "lora"')
    step = R.runs_dir() / cfg["run"]["name"] / "checkpoints" / "step_2" / "trainer"
    step.mkdir(parents=True)
    (step / ".metadata").write_text("")
    snap = tmp / "snap"
    snap.mkdir()
    (snap / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(R, "snapshot_dir", lambda c: snap)
    calls = []
    def sh(args, **k):
        calls.append([str(a) for a in args])
        if calls[-1][-4].endswith("drums_lora_merge.py"):
            Path(calls[-1][-1]).mkdir(parents=True)  # the merge creates the model directory
        return 0
    monkeypatch.setattr(R, "sh", sh)
    out = R.cmd_export(cfg, type("A", (), {"step": 2})())
    assert out == R.runs_dir() / "exports" / cfg["run"]["name"] / "step_2"
    exp, merge = calls
    assert exp[exp.index(next(a for a in exp if a.endswith("drums_lora_export.py"))) + 2] == str(out / "adapter")
    assert merge[-4:] == [str(R.HERE / "drums_lora_merge.py"), str(snap), str(out / "adapter"), str(out)]
    assert (out / "tokenizer.json").exists()  # the merged model is a complete model directory


def test_init_from_is_off_by_default(tmp_path):
    cfg = config(tmp_path)
    assert cfg["run"]["init_from"] == ""
    assert R.init_args(cfg) == []


@pytest.mark.parametrize("bad", ["relative/checkpoints/step_3", "/init/train/checkpoints", "/init/train/checkpoints/step_3/trainer", 3])
def test_init_from_must_be_a_step_dir(tmp_path, bad):
    with pytest.raises(ValueError, match="init_from"):
        config(tmp_path, run_extra=f"init_from = {json.dumps(bad)}")


def test_init_from_is_for_rl_only(tmp_path):
    with pytest.raises(ValueError, match="SFT run cannot"):
        config(tmp_path, run_extra='init_from = "/init/sft/checkpoints/step_5"\nmethod = "sft"')


def test_init_from_needs_a_complete_checkpoint(tmp_path):
    step = tmp_path / "other" / "checkpoints" / "step_5"
    (step / "trainer").mkdir(parents=True)
    cfg = config(tmp_path, run_extra=f'init_from = "{step}"')
    with pytest.raises(SystemExit, match="not a complete checkpoint"):
        R.init_args(cfg)
    (step / "trainer" / ".metadata").write_bytes(b"x")
    assert R.init_args(cfg) == ["--trainer.model.init-from", str(step)]


def test_the_loader_hook_is_off_unless_an_sft_run_asks_for_it(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = config(tmp_path / "a", 'method = "sft"', "")
    assert R.loader_env(plain, "sft") == {}
    asked = config(tmp_path / "b", 'method = "sft"', '[sft]\nloader_sharing_strategy = "file_system"\n')
    env = R.loader_env(asked, "sft")
    assert env["DRUMS_LOADER_SHARING_STRATEGY"] == "file_system" and env["OMP_NUM_THREADS"] == "1"
    assert env["PYTHONPATH"] == str(R.LOADER_HOOK) and (R.LOADER_HOOK / "sitecustomize.py").is_file()
    assert R.loader_env(asked, "rl") == {}          # reinforcement learning never gets it


@pytest.mark.parametrize("value", ["file_descriptor", "fork", "1"])
def test_a_bad_loader_sharing_strategy_is_refused(tmp_path, value):
    with pytest.raises(ValueError, match="loader_sharing_strategy"):
        config(tmp_path, 'method = "sft"', f'[sft]\nloader_sharing_strategy = "{value}"\n')


def test_the_sitecustomize_does_nothing_without_its_variable():
    import subprocess
    import sys
    probe = "import sys; print('torch' in sys.modules)"
    base = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "DRUMS_LOADER_SHARING_STRATEGY")}
    hook = {**base, "PYTHONPATH": str(R.LOADER_HOOK)}

    def run(env):
        return subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True).stdout.strip()
    assert run(hook) == "False"                     # on the path but not asked: torch is not even imported


def test_the_sitecustomize_sets_file_system_sharing_with_its_variable():
    pytest.importorskip("torch")
    import subprocess
    import sys
    probe = "import torch.multiprocessing as m; print(m.get_sharing_strategy())"
    base = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "DRUMS_LOADER_SHARING_STRATEGY")}
    env = {**base, "PYTHONPATH": str(R.LOADER_HOOK), "DRUMS_LOADER_SHARING_STRATEGY": "file_system"}
    out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True).stdout.strip()
    assert out == "file_system"
