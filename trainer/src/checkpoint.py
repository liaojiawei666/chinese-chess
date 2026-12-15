import os
from pathlib import Path

import torch
from torch import nn

import config as cfg
from train_sample import ReplayBuffer


def atomic_save(data, path: Path) -> None:
    """单个训练进程写入同目录临时文件，成功后再替换目标文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_model(model: nn.Module) -> None:
    atomic_save(model.state_dict(), cfg.MODEL_DIR / "model.pt")


def update_model(model: nn.Module, last_version: tuple[int, int] | None = None):
    """从同一个文件描述符读取版本和权重，避免替换期间两者不一致。"""
    path = cfg.MODEL_DIR / "model.pt"
    try:
        weights = path.open("rb")
    except FileNotFoundError:
        return last_version

    with weights:
        stat = os.fstat(weights.fileno())
        version = (stat.st_mtime_ns, stat.st_ino)
        if version != last_version:
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return version


def save_checkpoint(model, optimizer, global_step: int, replay: ReplayBuffer) -> None:
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "global_step": global_step,
        "replay_buffer": replay.state_dict(),
    }
    atomic_save(checkpoint, cfg.MODEL_DIR / "checkpoint.pt")


def load_checkpoint(model, optimizer, replay: ReplayBuffer) -> int:
    """恢复模型、优化器和经验回放，返回累计训练步数。"""
    path = cfg.MODEL_DIR / "checkpoint.pt"
    if not path.exists():
        return 0

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "replay_buffer" not in checkpoint:
        raise ValueError("checkpoint 缺少回放数据，请使用新的 --run-name 开始训练")
    replay.load_state_dict(checkpoint["replay_buffer"])
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["global_step"]
