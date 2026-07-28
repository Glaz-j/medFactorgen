#!/usr/bin/env python
"""Create a weighted single PEFT adapter from two compatible LoRA adapters."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


COPY_FILES = [
    "adapter_config.json",
    "README.md",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "training_args.bin",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-a", type=Path, required=True)
    parser.add_argument("--adapter-b", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weight-a", type=float, default=0.5)
    parser.add_argument("--weight-b", type=float, default=None)
    parser.add_argument(
        "--missing-key-policy",
        choices=["weighted_zero", "copy_a", "copy_b"],
        default="weighted_zero",
        help="How to handle keys present in only one adapter.",
    )
    parser.add_argument(
        "--copy-gatera-from",
        choices=["none", "a", "b"],
        default="none",
        help="Optionally copy gatera_state.pt from one source adapter.",
    )
    return parser.parse_args()


def copy_sidecar_files(src: Path, dst: Path) -> None:
    for name in COPY_FILES:
        src_path = src / name
        if src_path.exists():
            shutil.copy2(src_path, dst / name)


def main() -> None:
    args = parse_args()
    weight_a = float(args.weight_a)
    weight_b = float(1.0 - weight_a if args.weight_b is None else args.weight_b)
    model_a_path = args.adapter_a / "adapter_model.safetensors"
    model_b_path = args.adapter_b / "adapter_model.safetensors"
    if not model_a_path.exists():
        raise FileNotFoundError(model_a_path)
    if not model_b_path.exists():
        raise FileNotFoundError(model_b_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    copy_sidecar_files(args.adapter_a, args.output_dir)
    state_a = load_file(str(model_a_path))
    state_b = load_file(str(model_b_path))
    keys = sorted(set(state_a) | set(state_b))
    fused: dict[str, torch.Tensor] = {}
    only_a = []
    only_b = []
    shape_mismatch = []
    for key in keys:
        in_a = key in state_a
        in_b = key in state_b
        if in_a and in_b:
            if state_a[key].shape != state_b[key].shape:
                shape_mismatch.append(key)
                continue
            fused[key] = weight_a * state_a[key].float() + weight_b * state_b[key].float()
        elif in_a:
            only_a.append(key)
            if args.missing_key_policy == "copy_a":
                fused[key] = state_a[key]
            elif args.missing_key_policy == "copy_b":
                continue
            else:
                fused[key] = weight_a * state_a[key].float()
        else:
            only_b.append(key)
            if args.missing_key_policy == "copy_b":
                fused[key] = state_b[key]
            elif args.missing_key_policy == "copy_a":
                continue
            else:
                fused[key] = weight_b * state_b[key].float()
    if shape_mismatch:
        raise RuntimeError(f"Shape mismatch keys: {shape_mismatch[:20]}")
    save_file(fused, str(args.output_dir / "adapter_model.safetensors"))

    gatera_src: Path | None = None
    if args.copy_gatera_from == "a":
        gatera_src = args.adapter_a / "gatera_state.pt"
    elif args.copy_gatera_from == "b":
        gatera_src = args.adapter_b / "gatera_state.pt"
    if gatera_src is not None and gatera_src.exists():
        shutil.copy2(gatera_src, args.output_dir / "gatera_state.pt")

    summary = {
        "adapter_a": str(args.adapter_a),
        "adapter_b": str(args.adapter_b),
        "weight_a": weight_a,
        "weight_b": weight_b,
        "missing_key_policy": args.missing_key_policy,
        "copy_gatera_from": args.copy_gatera_from,
        "keys_a": len(state_a),
        "keys_b": len(state_b),
        "keys_fused": len(fused),
        "only_a": only_a,
        "only_b": only_b,
    }
    (args.output_dir / "adapter_fusion_config.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
