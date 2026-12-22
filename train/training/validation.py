"""固定验证集上的策略交叉熵、胜和负交叉熵和最佳着命中率。"""
import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F

from data.batch import TrainingBatch
from data.sample import iter_samples
from model import weights


def unpack_batch(rows, device):
    batch = TrainingBatch.from_samples(rows)
    totals = batch.policy.sum(1)
    if not torch.allclose(totals, torch.ones_like(totals)) or batch.policy[~batch.legal].any():
        raise ValueError("验证样本目标未归一化或包含非法走法")
    return batch.to_features(device, torch.float32)


def load_model(path: Path, device: torch.device) -> torch.nn.Module:
    model = weights.load_model(path)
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
