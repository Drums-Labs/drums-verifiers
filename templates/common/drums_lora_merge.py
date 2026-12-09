"""Merge a PEFT LoRA adapter into its base model's weights: a full bf16 model directory that vLLM and the evaluation
load like any export. Runs in the image's prime-rl venv, on CPU, one shard at a time:

    uv run --no-sync python drums_lora_merge.py <base snapshot dir> <adapter dir> <out dir>

For every adapted module `m`, W(m.weight) += (B @ A) * alpha / r, computed in float32 and stored in the base tensor's
dtype. The adapter's tensor names (`<module>.lora_A.weight`, drums_lora_export.py) are the base checkpoint's own module
names for the Qwen3 and Qwen3.5 families. Every adapter module must match exactly one base weight with the right shape,
or nothing is written: a merge that silently skipped a module would serve the base model under the trained one's name.
Shard file names and the index are kept, so the output is a drop-in model directory; config.json is copied unchanged
(the tokenizer and processor files are added by drums_rl.complete_export, as for any export).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PEFT_PREFIX = "base_model.model."


def adapter_modules(adapter_keys) -> dict[str, dict[str, str]]:
    """module -> {"A": key, "B": key}, from PEFT keys `[base_model.model.]<module>.lora_A.weight` / `...lora_B.weight`."""
    mods: dict[str, dict[str, str]] = {}
    for k in adapter_keys:
        for part, tag in (("lora_A", "A"), ("lora_B", "B")):
            suffix = f".{part}.weight"
            if k.endswith(suffix):
                # PEFT's own save_pretrained prefixes `base_model.model.`; drums_lora_export.py does not
                m = k[: -len(suffix)].removeprefix(PEFT_PREFIX)
                mods.setdefault(m, {})[tag] = k
    broken = sorted(m for m, v in mods.items() if set(v) != {"A", "B"})
    if broken:
        raise SystemExit(f"adapter modules without both lora_A and lora_B: {broken[:5]}")
    return mods


def merge(base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt") as f:
        ad = {k: f.get_tensor(k) for k in f.keys()}
    mods = adapter_modules(ad.keys())
    shards = sorted(base_dir.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no safetensors under {base_dir}")
    # check every module against the base before writing anything
    where: dict[str, Path] = {}
    for sh in shards:
        with safe_open(str(sh), framework="pt") as f:
            for k in f.keys():
                where[k] = sh
    missing = sorted(m for m in mods if f"{m}.weight" not in where)
    if missing:
        raise SystemExit(f"{len(missing)} adapter modules have no base weight, e.g. {missing[:3]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = 0
    for sh in shards:
        with safe_open(str(sh), framework="pt") as f:
            meta = f.metadata() or {"format": "pt"}
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for m, v in mods.items():
            k = f"{m}.weight"
            if where[k] != sh:
                continue
            w, a, b = tensors[k], ad[v["A"]], ad[v["B"]]
            if a.dim() != 2 or b.dim() != 2 or (b.shape[0], a.shape[1]) != tuple(w.shape) or a.shape[0] != b.shape[1]:
                raise SystemExit(f"{m}: lora_B {tuple(b.shape)} @ lora_A {tuple(a.shape)} does not fit {k} {tuple(w.shape)}")
            tensors[k] = (w.float() + (b.float() @ a.float()) * scale).to(w.dtype).contiguous()
            merged += 1
        save_file(tensors, str(out_dir / sh.name), metadata=meta)
    for extra in [*base_dir.glob("*.safetensors.index.json"), base_dir / "config.json"]:
        if extra.exists():
            shutil.copy(extra.resolve(), out_dir / extra.name)
    if merged != len(mods):
        raise SystemExit(f"merged {merged} of {len(mods)} adapter modules")
    size = sum(p.stat().st_size for p in out_dir.glob("*.safetensors"))
    return {"ok": True, "modules": merged, "scale": scale, "shards": len(shards), "bytes": size}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base_dir", type=Path)
    ap.add_argument("adapter_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args(argv)
    print(json.dumps(merge(a.base_dir, a.adapter_dir, a.out_dir)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
