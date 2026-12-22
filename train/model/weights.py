from dataclasses import asdict
from pathlib import Path

import torch

from config import ModelConfig
from . import Model, build_model


def atomic_save(data, path: Path) -> None:
    """写入同目录临时文件，成功后再替换目标文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def model_payload(model: Model) -> dict:
    return {"config": asdict(model.config), "model": model.state_dict()}


def read_weights(path: Path) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or not {"config", "model"} <= data.keys():
        raise ValueError(f"{path} 缺少 config 或 model，请先运行 train/scripts/migrate_weights.py")
    return data


def load_model(path: Path) -> Model:
    data = read_weights(path)
    model = build_model(ModelConfig(**data["config"]))
    model.load_state_dict(data["model"])
    return model


def restore_weights(model: Model, data: dict) -> None:
    if data["config"] != asdict(model.config):
        raise ValueError(f"权重配置 {data['config']} 与目标网络 {model.config} 不一致")
    model.load_state_dict(data["model"])
