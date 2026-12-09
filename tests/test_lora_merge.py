"""drums_lora_merge: the merged weights equal PEFT's own merge_and_unload, and a merge that cannot place every adapter
module writes nothing."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("drums_lora_merge", HERE.parent / "templates" / "common" / "drums_lora_merge.py")
lm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lm)


def test_adapter_modules_pairs_a_and_b_and_strips_the_peft_prefix():
    keys = ["model.layers.0.self_attn.q_proj.lora_A.weight", "model.layers.0.self_attn.q_proj.lora_B.weight",
            "base_model.model.model.layers.1.mlp.up_proj.lora_A.weight",
            "base_model.model.model.layers.1.mlp.up_proj.lora_B.weight"]
    assert lm.adapter_modules(keys) == {
        "model.layers.0.self_attn.q_proj": {"A": keys[0], "B": keys[1]},
        "model.layers.1.mlp.up_proj": {"A": keys[2], "B": keys[3]},
    }


def test_adapter_modules_refuses_a_half_pair():
    with pytest.raises(SystemExit, match="without both"):
        lm.adapter_modules(["model.layers.0.self_attn.q_proj.lora_A.weight"])


def _need(name: str):
    # the lora-merge CI job sets DRUMS_REQUIRE_TORCH: there a missing package fails the test instead of skipping it
    return importlib.import_module(name) if os.environ.get("DRUMS_REQUIRE_TORCH") else pytest.importorskip(name)


def _tiny(tmp_path: Path):
    torch, transformers, peft = _need("torch"), _need("transformers"), _need("peft")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
    base = transformers.Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    base_dir = tmp_path / "base"
    base.save_pretrained(base_dir, max_shard_size="20KB")  # several shards plus an index
    lcfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "up_proj", "down_proj"],
                           init_lora_weights=False)
    model = peft.get_peft_model(transformers.Qwen3ForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16), lcfg)
    ad_dir = tmp_path / "adapter"
    model.save_pretrained(ad_dir)
    ref = {k: v.clone() for k, v in model.merge_and_unload().state_dict().items()}
    return torch, base_dir, ad_dir, ref


def test_merge_matches_peft_merge_and_unload(tmp_path):
    torch, base_dir, ad_dir, ref = _tiny(tmp_path)
    from safetensors.torch import load_file
    assert len(list(base_dir.glob("*.safetensors"))) > 1
    out = tmp_path / "merged"
    r = lm.merge(base_dir, ad_dir, out)
    assert r["ok"] and r["modules"] == 2 * 4 and r["scale"] == 2.0
    got = {}
    for f in out.glob("*.safetensors"):
        got.update(load_file(f))
    assert set(got) == set(ref)
    changed = 0
    for k, v in ref.items():
        # PEFT merges in bf16, this merge in float32: within one bf16 step of each other
        assert torch.allclose(got[k].float(), v.float(), atol=2e-2, rtol=1e-2), k
        changed += int(not torch.equal(got[k], load_file(next(f for f in base_dir.glob("*.safetensors")
                                                                if k in load_file(f)))[k]))
    assert changed == 8
    assert json.loads((out / "config.json").read_text()) == json.loads((base_dir / "config.json").read_text())
    assert (out / "model.safetensors.index.json").exists()


def test_merge_refuses_a_module_the_base_does_not_have(tmp_path):
    torch, base_dir, ad_dir, _ = _tiny(tmp_path)
    from safetensors.torch import load_file, save_file
    ad = load_file(ad_dir / "adapter_model.safetensors")
    ad = {k.replace("layers.1.", "layers.7."): v for k, v in ad.items()}
    save_file(ad, str(ad_dir / "adapter_model.safetensors"))
    out = tmp_path / "merged"
    with pytest.raises(SystemExit, match="no base weight"):
        lm.merge(base_dir, ad_dir, out)
    assert not out.exists()
