"""为旧 PyTorch 权重补充模型配置，保留原件和断点中的训练状态。"""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ModelConfig
from model import build_model


def infer_config(state: dict) -> ModelConfig:
    channels = state["input_block.0.weight"].shape[0]
    hybrid = "pos_embed" in state
    prefix = "blocks." if hybrid else "residual_blocks."
    blocks = len({key.split(".")[1] for key in state if key.startswith(prefix)})
    if hybrid:
        bias = next(key for key in state if key.endswith(".rel_pos_bias_table"))
        heads = state[bias].shape[0]
        hidden = state[bias.replace("rel_pos_bias_table", "ffn.0.weight")].shape[0]
        return ModelConfig("hybrid", blocks, channels, heads, hidden // channels)
    arch = "base" if "policy_head.4.weight" in state else "resnet"
    return ModelConfig(arch, blocks, channels)


def migrate(path: Path, apply: bool) -> str:
    if path.is_symlink():
        raise ValueError("请指定原文件")
    original = path.stat()
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if "config" in raw and "model" in raw:
        return "已迁移"
    data = raw if "model" in raw else {"model": raw}
    config = infer_config(data["model"])
    build_model(config).load_state_dict(data["model"])
    if apply:
        backup = path.with_suffix(".pt.bak")
        with TemporaryDirectory(dir=path.parent) as tmp:
            converted = Path(tmp) / path.name
            torch.save({**data, "config": asdict(config)}, converted)
            converted.chmod(original.st_mode & 0o777)
            backup.hardlink_to(path)
            current = path.stat()
            if not backup.samefile(path) or (current.st_ino, current.st_mtime_ns) != (
                original.st_ino, original.st_mtime_ns
            ):
                raise RuntimeError("源文件发生变化")
            converted.replace(path)
    return config.arch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="权重文件或目录")
    parser.add_argument("--apply", action="store_true", help="备份为 .pt.bak 后替换，默认仅检查")
    args = parser.parse_args()
    failed = False
    for root in args.paths:
        for path in sorted(root.rglob("*.pt")) if root.is_dir() else [root]:
            try:
                print(path, migrate(path, args.apply))
            except Exception as exc:
                print(path, "失败", str(exc)[:200], file=sys.stderr)
                failed = True
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
