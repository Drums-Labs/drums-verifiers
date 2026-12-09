"""drums_rl: [run] method = sft and [run] adapter = lora render valid prime-rl configs; the defaults stay the D1 recipe."""
from __future__ import annotations

import importlib.util
import json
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
