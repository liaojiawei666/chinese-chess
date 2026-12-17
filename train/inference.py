from copy import deepcopy
from queue import Queue
from threading import Event, Lock, Thread

import numpy as np
import torch

from position import state_to_features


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


def _forward_outputs(
    model,
    states,
    rows: torch.Tensor,
    actions: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    *,
    non_blocking: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """统一前向核心：展开特征 → 网络前向 → 合法动作 softmax + 行棋方期望价值。"""
    features = state_to_features(states, device, dtype, non_blocking=non_blocking)
    policy, wdl_logits = model(features)
    rows_dev = rows.to(device, dtype=torch.long, non_blocking=non_blocking)
    actions_dev = actions.to(device, non_blocking=non_blocking)
    probabilities = _legal_probabilities(policy, rows_dev, actions_dev)
    # Rust MCTS 使用行棋方的期望价值，和棋贡献为 0。
    win, _, loss = wdl_logits.float().softmax(dim=1).unbind(dim=1)
    return probabilities, win - loss


def _action_rows(batch_size: int, action_offsets: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(batch_size, dtype=np.int32), np.diff(action_offsets))


@torch.inference_mode()
def infer(model, states, action_offsets, action_ids, device: torch.device, dtype: torch.dtype):
    rows = torch.from_numpy(_action_rows(len(states), action_offsets))
    actions = torch.from_numpy(action_ids.astype(np.int32))
    return _forward_outputs(model, states, rows, actions, device, dtype)


class ModelUpdates:
    """只保留最新快照。CPU 独立副本在训练线程中完成复制。"""

    def __init__(self):
        self.lock = Lock()
        self.pending = None

    def has_pending(self) -> bool:
        with self.lock:
            return self.pending is not None

    def publish(self, model) -> None:
        weights = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
        with self.lock:
            self.pending = weights

    def apply(self, model) -> None:
        with self.lock:
            weights, self.pending = self.pending, None
        if weights is not None:
            model.load_state_dict(weights)


class _CudaSlot:
    """单个异步推理槽位：独立 CUDA 流、完成事件及可复用 pinned 主机缓冲。"""

    def __init__(self, device: torch.device):
        self.stream = torch.cuda.Stream(device=device)
        self.event = torch.cuda.Event()
        self.free = Event()
        self.free.set()
        self._states = None
        self._rows = None
        self._actions = None
        self._out = None

    def stage_inputs(self, states: np.ndarray, action_offsets: np.ndarray, action_ids: np.ndarray):
        batch_size = len(states)
        if self._states is None or self._states.shape[0] < batch_size or self._states.shape[1:] != states.shape[1:]:
            self._states = torch.empty((batch_size, *states.shape[1:]), dtype=torch.int8, pin_memory=True)
        states_pin = self._states[:batch_size]
        states_pin.numpy()[:] = states

        num_actions = len(action_ids)
        if num_actions == 0:
            return states_pin, torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int32)
        if self._rows is None or self._rows.numel() < num_actions:
            self._rows = torch.empty(num_actions, dtype=torch.int32, pin_memory=True)
            self._actions = torch.empty(num_actions, dtype=torch.int32, pin_memory=True)
        rows_pin = self._rows[:num_actions]
        actions_pin = self._actions[:num_actions]
        rows_pin.numpy()[:] = _action_rows(batch_size, action_offsets)
        actions_pin.numpy()[:] = action_ids
        return states_pin, rows_pin, actions_pin

    def stage_output(self, total: int) -> torch.Tensor:
        if self._out is None or self._out.numel() < total:
            self._out = torch.empty(total, dtype=torch.float32, pin_memory=True)
        return self._out[:total]


class Predictor:
    """自对弈推理器：持有独立只读模型副本，在批次间接收训练线程发布的最新权重。"""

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

    def update(self, model) -> None:
        if self.model is not None:
            self.updates.publish(model)

    @torch.inference_mode()
    def submit(self, states, action_offsets, action_ids, slot: _CudaSlot, before_update=None) -> torch.Tensor:
        model = self._active_model()
        if self.updates.has_pending():
            if before_update is not None:
                before_update()
            self.updates.apply(self.model)
            slot.stream.wait_stream(torch.cuda.current_stream(self.device))

        states_pin, rows_pin, actions_pin = slot.stage_inputs(states, action_offsets, action_ids)
        with torch.cuda.stream(slot.stream):
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16):
                probabilities, values = _forward_outputs(
                    model, states_pin, rows_pin, actions_pin, self.device, self.dtype, non_blocking=True,
                )
            gpu_out = torch.cat((values, probabilities))
            host_out = slot.stage_output(len(gpu_out))
            host_out.copy_(gpu_out, non_blocking=True)
            slot.event.record(slot.stream)
        return host_out

    @torch.inference_mode()
    def __call__(self, states, action_offsets, action_ids):
        model = self._active_model()
        self.updates.apply(self.model)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16):
            probabilities, values = infer(model, states, action_offsets, action_ids, self.device, self.dtype)
        result = torch.cat((values, probabilities)).cpu().numpy()
        return result[: len(states)], result[len(states) :]


def _serve_cuda(source, predictor: Predictor, on_batch) -> None:
    slots = [_CudaSlot(predictor.device) for _ in range(2)]
    complete_queue: Queue = Queue(maxsize=2)
    error: list[BaseException] = []

    def complete_worker():
        while (item := complete_queue.get()) is not None:
            batch, n_states, host_out, slot = item
            try:
                slot.event.synchronize()
                arr = host_out.numpy()
                batch.complete(arr[:n_states], arr[n_states:])
                if on_batch is not None:
                    on_batch(n_states)
            except BaseException as exc:
                if not error:
                    error.append(exc)
            finally:
                slot.free.set()
                complete_queue.task_done()
        complete_queue.task_done()

    worker = Thread(target=complete_worker, name="infer-complete", daemon=True)
    worker.start()
    slot_idx = 0
    try:
        while (batch := source.next_inference_batch()) is not None:
            if error:
                raise error[0]
            slot = slots[slot_idx]
            slot_idx ^= 1
            slot.free.wait()
            slot.free.clear()
            try:
                host_out = predictor.submit(
                    batch.states,
                    batch.action_offsets,
                    batch.action_ids,
                    slot,
                    before_update=complete_queue.join,
                )
            except BaseException:
                slot.free.set()
                raise
            complete_queue.put((batch, len(batch.states), host_out, slot))
    finally:
        complete_queue.put(None)
        worker.join()
    if error:
        raise error[0]


def serve(source, predict, on_batch=None) -> None:
    if isinstance(predict, Predictor) and predict.device.type == "cuda":
        _serve_cuda(source, predict, on_batch)
        return
    while (batch := source.next_inference_batch()) is not None:
        values, probabilities = predict(batch.states, batch.action_offsets, batch.action_ids)
        batch.complete(values, probabilities)
        if on_batch is not None:
            on_batch(len(batch.states))
