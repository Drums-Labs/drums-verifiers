"""Export the LoRA adapter of a prime-rl checkpoint as a PEFT directory vLLM loads (--lora-modules name=<dir>):
adapter_model.safetensors + adapter_config.json, in bfloat16. Runs in the image's prime-rl venv, on CPU:

    uv run --no-sync python drums_lora_export.py <checkpoints/step_N> <out dir> --rank 16 --alpha 32 --base <repo>

prime-rl's own converter (tools/convert_dcp_to_bf16.py) refuses a LoRA checkpoint, and the trainer only writes a PEFT
adapter for its weight broadcasts (the last two steps are kept), so the adapter of the step the run picks is read
from the DCP checkpoint here. Only the lora_A / lora_B tensors are read. Their names are the trainer's own
(`app.model.<module>.lora_A` -> `<module>.lora_A.weight`), the same names the weight broadcast hands vLLM during
training (LoRAState.adapter_state_dict: `<module>.<lora_A.weight>`; the HF adapter converter is a no-op for the
Qwen3 and Qwen3.5 families, the only LoRA families in the Drums catalog).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PREFIX = "app.model."


def adapter_keys(metadata_keys) -> dict[str, str]:
    """DCP key -> PEFT key, for every LoRA tensor of the model."""
    out = {}
    for k in metadata_keys:
        if not k.startswith(PREFIX):
            continue
        name = k[len(PREFIX):]
        for part in ("lora_A", "lora_B"):
            if name.endswith(f".{part}"):
                out[k] = f"{name}.weight"
            elif name.endswith(f".{part}.weight"):
                out[k] = name
    return out


def adapter_config(base: str, rank: int, alpha: float, modules: list[str]) -> dict:
    return {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base, "r": rank,
            "lora_alpha": alpha, "lora_dropout": 0.0, "bias": "none", "target_modules": modules}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--base", required=True, help="the base model's repo id, written into adapter_config.json")
    a = ap.parse_args(argv)

    import torch
    import torch.distributed.checkpoint as dcp
    from safetensors.torch import save_file
    from torch.distributed.checkpoint import FileSystemReader

    dcp_dir = a.step_dir / "trainer" if (a.step_dir / "trainer" / ".metadata").exists() else a.step_dir
    if not (dcp_dir / ".metadata").exists():
        raise SystemExit(f"no DCP checkpoint under {a.step_dir}")
    md = FileSystemReader(dcp_dir).read_metadata()
    names = adapter_keys(md.state_dict_metadata.keys())
    if not names:
        raise SystemExit(f"{a.step_dir} has no LoRA tensors: it is a full-parameter checkpoint")
    state = {}
    for k in names:
        meta = md.state_dict_metadata[k]
        state[k] = torch.empty(meta.size, dtype=meta.properties.dtype)
    dcp.load(state, checkpoint_id=dcp_dir, no_dist=True)
    out = {names[k]: v.to(torch.bfloat16).contiguous() for k, v in state.items()}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(a.out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    mods = sorted({k[: k.rindex(".lora_")].rsplit(".", 1)[-1] for k in out})
    (a.out_dir / "adapter_config.json").write_text(json.dumps(adapter_config(a.base, a.rank, a.alpha, mods), indent=2))
    print(json.dumps({"ok": True, "tensors": len(out), "target_modules": mods,
                      "bytes": (a.out_dir / "adapter_model.safetensors").stat().st_size}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
