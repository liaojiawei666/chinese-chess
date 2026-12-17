"""固定验证集上的策略交叉熵、胜和负交叉熵和最佳着命中率。"""
import argparse
import json
import re
from itertools import islice
from pathlib import Path
from struct import Struct

import numpy as np
import torch
from torch.nn import functional as F

from chess_engine import unpack_samples
from network import PolicyValueNet
from position import state_to_features

FRAME_HEADER = Struct("<I")
SAMPLE_HEADER = Struct("<H")


def iter_samples(path: Path):
    """按帧读取二进制样本文件，逐条产出不含 2 字节长度头的压缩样本。"""
    with path.open("rb") as stream:
        while header := stream.read(FRAME_HEADER.size):
            if len(header) != FRAME_HEADER.size:
                raise ValueError("损坏的样本帧头")
            (size,) = FRAME_HEADER.unpack(header)
            data = stream.read(size)
            if not size or len(data) != size:
                raise ValueError("损坏的样本帧")
            view = memoryview(data)
            offset = 0
            while offset < len(view):
                if offset + SAMPLE_HEADER.size > len(view):
                    raise ValueError("训练样本长度无效")
                (sample_size,) = SAMPLE_HEADER.unpack_from(view, offset)
                sample_end = offset + sample_size
                if sample_size <= SAMPLE_HEADER.size or sample_end > len(view):
                    raise ValueError("训练样本长度无效")
                yield view[offset + SAMPLE_HEADER.size : sample_end]
                offset = sample_end


def unpack_batch(rows, device):
    states, legal, target, classes = unpack_samples(rows)
    if not np.allclose(target.sum(1), 1) or np.any(target[~legal]):
        raise ValueError("验证样本目标未归一化或包含非法走法")
    return (
        state_to_features(states, device, torch.float32),
        torch.from_numpy(legal).to(device),
        torch.from_numpy(target).to(device),
        torch.from_numpy(classes).to(device),
    )


def load_model(path: Path, device: torch.device) -> PolicyValueNet:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    state = raw["model"] if isinstance(raw, dict) and isinstance(raw.get("model"), dict) else raw
    channels = int(state["input_block.0.weight"].shape[0])
    blocks = max(
        int(m.group(1))
        for key in state
        if (m := re.match(r"^residual_blocks\.(\d+)\.", key))
    ) + 1
    model = PolicyValueNet(blocks=blocks, channels=channels)
    model.load_state_dict(state)
    return model.to(device=device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def validate(model, path: Path, device: torch.device, batch_size: int = 256) -> dict:
    source = iter_samples(path)
    count = 0
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    while batch := list(islice(source, batch_size)):
        features, legal, target, classes = unpack_batch(batch, device)
        policy, wdl = model(features)
        policy = policy.float().masked_fill(~legal, torch.finfo(torch.float32).min)
        # 多个并列最优着均计为命中。
        hit = target.gather(1, policy.argmax(1, keepdim=True)) == target.amax(1, keepdim=True)
        totals += torch.stack((
            F.cross_entropy(policy, target, reduction="sum"),
            F.cross_entropy(wdl.float(), classes, reduction="sum"),
            hit.sum(),
            torch.special.entr(target).sum(),
        ))
        count += len(batch)
    if not count:
        raise ValueError("验证集为空")
    policy, wdl, top1, entropy = (totals / count).tolist()
    return dict(
        samples=count,
        policy_loss=policy,
        wdl_loss=wdl,
        loss=policy + wdl,
        top1=top1,
        target_entropy=entropy,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    parser.add_argument("weights", nargs="+", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path in args.weights:
        metrics = validate(load_model(path, device), args.validation, device)
        print(json.dumps(dict(weights=str(path), **metrics)), flush=True)
