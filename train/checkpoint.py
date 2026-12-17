from pathlib import Path

import torch
from torch import nn

from train_data import TrainData


def atomic_save(data, path: Path) -> None:
    """写入同目录临时文件，成功后再替换目标文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_model(model: nn.Module, model_dir: Path) -> Path:
    path = model_dir / "model.pt"
    atomic_save(model.state_dict(), path)
    return path


def save_snapshot(model: nn.Module, step: int, model_dir: Path) -> Path:
    path = model_dir / "snapshots" / f"{step:08d}.pt"
    atomic_save(model.state_dict(), path)
    return path


def save_checkpoint(
    model: nn.Module,
    optimizer,
    global_step: int,
    data: TrainData,
    model_dir: Path,
) -> None:
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "global_step": global_step,
        "replay_buffer": data.snapshot(),
    }
    atomic_save(checkpoint, model_dir / "checkpoint.pt")


def load_checkpoint(
    model: nn.Module,
    optimizer,
    data: TrainData,
    model_dir: Path,
) -> int:
    """恢复模型、优化器和经验回放，返回累计训练步数。"""
    path = model_dir / "checkpoint.pt"
    if not path.exists():
        return 0

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    data.restore(checkpoint["replay_buffer"])
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["global_step"]
