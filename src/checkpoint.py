from pathlib import Path

import torch
from torch import nn

import config as cfg
from train_data import TrainData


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


def save_checkpoint(model, optimizer, global_step: int, data: TrainData) -> None:
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "global_step": global_step,
        "replay_buffer": data.snapshot(),
    }
    atomic_save(checkpoint, cfg.MODEL_DIR / "checkpoint.pt")


def load_checkpoint(model, optimizer, data: TrainData, *, reset_replay: bool = False) -> int:
    """恢复模型、优化器和经验回放，返回累计训练步数。"""
    path = cfg.MODEL_DIR / "checkpoint.pt"
    if not path.exists():
        return 0

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint.get("replay_buffer"), bytes):
        raise ValueError("checkpoint 回放格式不匹配，请使用新的 --run-name 开始训练")
    data.restore(checkpoint["replay_buffer"], reset_replay=reset_replay)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["global_step"]
