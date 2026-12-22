import math

import torch
from torch import nn
from torch.nn import functional as F

import config as cfg


def policy_loss(logits, legal_actions, target_policies):
    """只在合法动作上归一化，目标为 MCTS 访问次数分布。"""
    # 软标签交叉熵会计算 0 × log(p)，这里用有限负值避免 0 × (-inf)。
    masked_logits = logits.float().masked_fill(~legal_actions, torch.finfo(torch.float32).min)
    return F.cross_entropy(masked_logits, target_policies)


def learning_rate(progress: float) -> float:
    """按训练进度线性预热，再余弦衰减到最低学习率。"""
    progress = min(progress, 1.0)
    if progress < cfg.WARMUP_RATIO:
        ratio = progress / cfg.WARMUP_RATIO
    else:
        decay = (progress - cfg.WARMUP_RATIO) / (1.0 - cfg.WARMUP_RATIO)
        ratio = 0.5 * (1.0 + math.cos(math.pi * decay))
    return cfg.MIN_LEARNING_RATE + (cfg.LEARNING_RATE - cfg.MIN_LEARNING_RATE) * ratio


def train_step(model, optimizer, batch, device, dtype):
    return train_features(model, optimizer, *batch.to_features(device, dtype))


def train_features(model, optimizer, features, legal_mask, policy_targets, wdl_targets):
    device, dtype = features.device, features.dtype
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        policy_logits, wdl_logits = model(features)

    policy_error = policy_loss(policy_logits, legal_mask, policy_targets)
    wdl_error = F.cross_entropy(wdl_logits.float(), wdl_targets)
    loss = policy_error + wdl_error

    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
    optimizer.step()
    return policy_error.detach(), wdl_error.detach()
