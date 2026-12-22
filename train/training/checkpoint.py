from pathlib import Path

from model import Model
from model.weights import atomic_save, model_payload, read_weights, restore_weights
from data.supervised import SupervisedLoader
from data.reinforcement import ReinforcementLoader

Loader = SupervisedLoader | ReinforcementLoader


def save_model(model: Model, model_dir: Path) -> Path:
    path = model_dir / "model.pt"
    atomic_save(model_payload(model), path)
    return path


def save_snapshot(model: Model, step: int, model_dir: Path) -> Path:
    path = model_dir / "snapshots" / f"{step:08d}.pt"
    atomic_save(model_payload(model), path)
    return path


def save_checkpoint(
    model: Model,
    optimizer,
    global_step: int,
    data: Loader,
    model_dir: Path,
) -> None:
    checkpoint = {
        **model_payload(model),
        "optimizer": optimizer.state_dict(),
        "global_step": global_step,
        "data": data.state_dict(),
    }
    atomic_save(checkpoint, model_dir / "checkpoint.pt")


def load_checkpoint(
    model: Model,
    optimizer,
    data: Loader,
    model_dir: Path,
) -> int:
    """恢复模型、优化器和数据加载进度，返回累计训练步数。"""
    path = model_dir / "checkpoint.pt"
    if not path.exists():
        return 0

    checkpoint = read_weights(path)
    restore_weights(model, checkpoint)
    data.load_state_dict(checkpoint["data"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["global_step"]
