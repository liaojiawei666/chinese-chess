"""按有效走法统计交叉熵和 Top-k 命中率。"""
from itertools import islice
import time

import torch
from torch.nn import functional as F

from .dataset import batches


@torch.inference_mode()
def evaluate(model, path, length, batch_size, limit=None, *, deadline=float("inf")):
    model.eval()
    device = next(model.parameters()).device
    count = 0
    loss = 0.0
    hits = {1: 0, 3: 0, 5: 0}
    for batch in islice(batches(path, length, batch_size, split="validation"), limit):
        if time.monotonic() >= deadline:
            return None
        *inputs, target = (x.to(device) for x in batch)
        valid = target != -100
        logits = model(*inputs)[valid]
        target = target[valid]
        count += target.numel()
        loss += F.cross_entropy(logits, target, reduction="sum").item()
        correct = logits.topk(5).indices == target[:, None]
        for k in hits:
            hits[k] += correct[:, :k].any(-1).sum().item()
    if not count:
        raise ValueError("没有可验证的连续局面")
    return dict(count=count, loss=loss / count,
                **{f"top{k}": v / count for k, v in hits.items()})
