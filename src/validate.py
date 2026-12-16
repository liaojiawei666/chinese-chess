"""固定监督样本上的策略交叉熵、胜和负交叉熵和最佳着命中率。"""
import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import config as cfg
from network import PolicyValueNet
from position import state_to_features
from split_supervised import samples
from chess_engine import unpack_samples


def unpack_batch(rows, device):
    # 与回放池一致，旧版 split-v1 的红方编码为 0。
    rows = [bytes(row[:90]) + b"\xff" + bytes(row[91:]) if len(row) > 90 and row[90] == 0 else row
            for row in rows]
    states, legal, target, classes = unpack_samples(rows)
    if not np.allclose(target.sum(1), 1) or np.any(target[~legal]):
        raise ValueError("监督目标未归一化或包含非法走法")
    return (state_to_features(states, device, torch.float32), torch.from_numpy(legal).to(device),
            torch.from_numpy(target).to(device), torch.from_numpy(classes).to(device))


def load_model(path, device):
    model = PolicyValueNet()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state))
    return model.to(device=device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def validate(model, path, device, batch_size=256):
    source = samples(path)
    count = 0
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    while batch := list(islice(source, batch_size)):
        features, legal, target, classes = unpack_batch(batch, device)
        policy, wdl = model(features)
        policy = policy.float().masked_fill(~legal, torch.finfo(torch.float32).min)
        # 多个并列最优着均计为命中。
        hit = target.gather(1, policy.argmax(1, keepdim=True)) == target.amax(1, keepdim=True)
        totals += torch.stack((F.cross_entropy(policy, target, reduction="sum"),
                               F.cross_entropy(wdl.float(), classes, reduction="sum"),
                               hit.sum(), torch.special.entr(target).sum()))
        count += len(batch)
    if not count:
        raise ValueError("验证集为空")
    policy, wdl, top1, entropy = (totals / count).tolist()
    return dict(samples=count, policy_loss=policy, wdl_loss=wdl, loss=policy + wdl,
                top1=top1, target_entropy=entropy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    parser.add_argument("weights", nargs="+", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path in args.weights:
        metrics = validate(load_model(path, device), args.validation, device)
        print(json.dumps(dict(weights=str(path), **metrics)), flush=True)
