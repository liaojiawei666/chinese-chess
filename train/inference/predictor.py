from copy import deepcopy
from threading import Lock

import torch

from inference.buffer import InferInputBatch
from data.position import state_to_features


def _legal_probabilities(policy: torch.Tensor, rows: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """只取合法动作的分数，按局面分别做数值稳定的 softmax，保持 Rust 动作顺序。"""
    batch_size = len(policy)
    logits = policy[rows, actions].float()
    maxima = logits.new_full((batch_size,), -torch.inf)
    maxima.scatter_reduce_(0, rows, logits, reduce="amax")
    weights = (logits - maxima[rows]).exp()
    totals = logits.new_zeros(batch_size)
    totals.scatter_add_(0, rows, weights)
    return weights / totals[rows]


class ModelUpdates:
    """只保留最新快照。CPU 独立副本在训练线程中完成复制。"""

    def __init__(self):
        self.lock = Lock()
        self.pending = None

    def publish(self, model) -> None:
        weights = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
        with self.lock:
            self.pending = weights

    def apply(self, model) -> None:
        with self.lock:
            weights, self.pending = self.pending, None
        if weights is not None:
            model.load_state_dict(weights)


class Predictor:
    """推理器：持有独立只读模型副本，在批次间接收训练线程发布的最新权重。"""

    def __init__(self, model, device: torch.device, dtype: torch.dtype):
        self.source = model
        self.model = None
        self.compiled = None
        self.device = device
        self.dtype = dtype
        self.updates = ModelUpdates()

    def _active_model(self):
        if self.model is None:
            raise RuntimeError("predictor has not been prepared")
        return self.compiled if self.compiled is not None else self.model

    def prepare(self) -> None:
        # 在训练线程启动推理前复制，避免与训练步并发读权重。
        self.updates = ModelUpdates()
        self.model = deepcopy(self.source).eval().requires_grad_(False)
        self.compiled = torch.compile(self.model, dynamic=True) if self.device.type == "cuda" else None

        if self.device.type == "cuda":
            self.prepared = torch.cuda.current_stream(self.device).record_event()

    def update(self, model) -> None:
        if self.model is not None:
            self.updates.publish(model)

    @torch.inference_mode()
    def __call__(self, batch: InferInputBatch):
        model = self._active_model()
        self.updates.apply(self.model)
        counts = batch.legal_action_counts.int()
        rows = torch.repeat_interleave(counts, output_size=len(batch.legal_actions)).long()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16):
            features = state_to_features(batch.states, self.device, self.dtype)
            policy, wdl = model(features)
            probs = _legal_probabilities(policy, rows, batch.legal_actions.int())
            win, _, loss = wdl.float().softmax(dim=1).unbind(dim=1)
        return win - loss, probs
