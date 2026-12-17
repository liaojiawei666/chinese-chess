#!/usr/bin/env python3
"""将 PyTorch PolicyValueNet 权重（model.pt / checkpoint.pt）导出为 ONNX，供纯 Rust `play` 使用。"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))

import config as cfg
from network import PolicyValueNet


def extract_state_dict(raw: object) -> dict[str, torch.Tensor]:
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        return raw["model"]
    if isinstance(raw, dict):
        return raw
    raise ValueError("Unsupported checkpoint format: expected a state_dict or dict with 'model' key")


def infer_architecture(state_dict: dict[str, torch.Tensor]) -> tuple[int, int]:
    channels = int(state_dict["input_block.0.weight"].shape[0])
    block_indices = [
        int(m.group(1))
        for key in state_dict
        if (m := re.match(r"^residual_blocks\.(\d+)\.", key))
    ]
    if not block_indices:
        raise ValueError("Could not infer residual block count from state_dict")
    blocks = max(block_indices) + 1
    return blocks, channels


def export_onnx(input_path: Path, output_path: Path) -> None:
    raw = torch.load(input_path, map_location="cpu", weights_only=True)
    state_dict = extract_state_dict(raw)
    blocks, channels = infer_architecture(state_dict)

    model = PolicyValueNet(blocks=blocks, channels=channels)
    model.load_state_dict(state_dict)
    model.eval()

    dummy = torch.zeros((1, cfg.INPUT_CHANNELS, cfg.HEIGHT, cfg.WIDTH), dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".part")

    with torch.inference_mode():
        torch.onnx.export(
            model,
            (dummy,),
            str(tmp_path),
            input_names=["states"],
            output_names=["policy_logits", "wdl_logits"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    tmp_path.replace(output_path)
    print(f"Exported {output_path} (blocks={blocks}, channels={channels})")


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 PolicyValueNet 为 ONNX 模型")
    parser.add_argument("input", type=Path, help="输入权重路径（model.pt 或 checkpoint.pt）")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=None,
        help="输出 .onnx 路径（默认与输入同目录同名，后缀改为 .onnx）",
    )
    args = parser.parse_args()
    output_path = args.output or args.input.with_suffix(".onnx")
    export_onnx(args.input, output_path)


if __name__ == "__main__":
    main()
