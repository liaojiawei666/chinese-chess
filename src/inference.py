from copy import deepcopy
from threading import Lock

import numpy as np
import torch

from position import state_to_features


def legal_probabilities(policy, action_offsets, action_ids):
    """只取合法动作的分数，按局面分别计算 softmax，保持 Rust 的动作顺序。"""
    batch_size = len(policy)
    rows = np.repeat(np.arange(batch_size, dtype=np.int32), np.diff(action_offsets))
    rows = torch.from_numpy(rows).to(policy.device, dtype=torch.long)
    actions = torch.from_numpy(action_ids.astype(np.int32)).to(policy.device)
    logits = policy[rows, actions].float()

    # 每个局面减去自己的最大分数，避免指数溢出。
    maxima = logits.new_full((batch_size,), -torch.inf)
    maxima.scatter_reduce_(0, rows, logits, reduce="amax")
    weights = (logits - maxima[rows]).exp()
    totals = logits.new_zeros(batch_size)
    totals.scatter_add_(0, rows, weights)
    return weights / totals[rows]


@torch.inference_mode()
def infer(model, states, action_offsets, action_ids, device, dtype):
    features = state_to_features(states, device, dtype)
    policy, wdl_logits = model(features)
    probabilities = legal_probabilities(policy, action_offsets, action_ids)

    # Rust MCTS 使用行棋方的期望价值，和棋贡献为 0。
    win, _, loss = wdl_logits.float().softmax(dim=1).unbind(dim=1)
    return probabilities, win - loss


class ModelUpdates:
    """只保留最新快照。CPU 独立副本在训练线程中完成复制。"""

    def __init__(self):
        self.lock = Lock()
        self.pending = None

    def publish(self, model):
        weights = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
        with self.lock:
            self.pending = weights

    def apply(self, model):
        with self.lock:
            weights, self.pending = self.pending, None
        if weights is not None:
            model.load_state_dict(weights)


class Predictor:
    """自对弈使用恢复后的模型副本，评估直接借用只读模型。"""

    def __init__(self, model, device, dtype, *, shared=False):
        self.source = model
        self.model = model if shared else None
        self.device = device
        self.dtype = dtype
        self.updates = ModelUpdates()

    def prepare(self):
        # 在训练线程启动推理前复制，避免首批监督训练与复制权重并发。
        self.updates = ModelUpdates()
        self.model = deepcopy(self.source).eval().requires_grad_(False)

    def update(self, model):
        if self.model is not None:
            self.updates.publish(model)

    @torch.inference_mode()
    def __call__(self, states, action_offsets, action_ids):
        if self.model is None:
            raise RuntimeError("predictor has not been prepared")
        self.updates.apply(self.model)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16):
            probabilities, values = infer(
                self.model, states, action_offsets, action_ids, self.device, self.dtype
            )
        result = torch.cat((values, probabilities)).cpu().numpy()
        return result[:len(states)], result[len(states):]


def serve(source, predictors, on_batch=None):
    while (batch := source.next_inference_batch()) is not None:
        predict = predictors[batch.model_id]
        values, probabilities = predict(batch.states, batch.action_offsets, batch.action_ids)
        batch.complete(values, probabilities)
        if on_batch is not None:
            on_batch(len(batch.states))
