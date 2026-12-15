import select
import signal
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress

import numpy as np
import torch

import config as cfg
from checkpoint import update_model
from position import STATE, decode_state, encode_state
from unix_socket import UnixSocketClient

try:
    from chess_decode import decode_states as decode_states_rust
except ModuleNotFoundError as exc:
    if exc.name != "chess_decode":
        raise
    decode_states_rust = None


def decode_states_python(encoded, states):
    """Python reference decoder for a contiguous batch of compact states."""
    for index, state in enumerate(states):
        decode_state(encoded, index * STATE.size, state)


def decode_states(encoded, states):
    if decode_states_rust is None:
        decode_states_python(encoded, states)
        return
    decode_states_rust(np.frombuffer(encoded, np.uint8), states)


def infer_data_loader(client: UnixSocketClient, capacity: int):
    """每帧对应一个 batch，缓存视图只在下一次迭代前有效。"""
    states = np.empty(
        (capacity, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH), np.int8
    )

    while (data := client.read_frame()) is not None:
        (batch_size,) = struct.unpack_from("<I", data)
        # 偏移表为小端 u32，偏移量以动作个数计。动作编号为小端 u16。
        action_offsets = np.frombuffer(data, "<u4", batch_size + 1, offset=4)
        offset = 4 + action_offsets.nbytes
        states_end = offset + batch_size * STATE.size
        batch_states = states[:batch_size]
        decode_states(memoryview(data)[offset:states_end], batch_states)
        action_ids = np.frombuffer(data, "<u2", offset=states_end)
        yield batch_states, action_offsets, action_ids


def prefetch_batches(client: UnixSocketClient, capacity: int):
    """两个迭代器各持有一个解码缓冲区，单个后台线程按顺序读下一帧。"""
    current = infer_data_loader(client, capacity)
    spare = infer_data_loader(client, capacity)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference-reader") as reader:
        pending = reader.submit(next, current, None)
        try:
            while (batch := pending.result()) is not None:
                pending = reader.submit(next, spare, None)
                yield batch
                current, spare = spare, current
        finally:
            # 推理异常或提前退出时，先唤醒阻塞在 read_frame 的线程再 join。
            if not pending.done():
                with suppress(OSError):
                    client.stop_reading()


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
    features = encode_state(states, device, dtype)
    policy, wdl_logits = model(features)
    probabilities = legal_probabilities(policy, action_offsets, action_ids)

    # Rust MCTS 使用行棋方的期望价值，和棋贡献为 0。
    win, _, loss = wdl_logits.float().softmax(dim=1).unbind(dim=1)
    return probabilities, win - loss


def serve_arena(current, previous, device, dtype, batch_size):
    """每条连接至多有一个未应答批次，按就绪顺序共用同一张 GPU。"""
    streams = {client.conn: (model, client, infer_data_loader(client, batch_size))
               for model, client in (current, previous)}
    while streams:
        ready, _, _ = select.select(list(streams), [], [])
        for conn in ready:
            model, client, batches = streams[conn]
            batch = next(batches, None)
            if batch is None:
                del streams[conn]
                continue
            with torch.autocast(device.type, dtype=dtype, enabled=dtype == torch.bfloat16):
                probabilities, values = infer(model, *batch, device, dtype)
            client.write_frame(torch.cat((values, probabilities)).cpu().numpy().tobytes())


def serve(model, client, device, dtype, batch_size: int, *, selfplay=False, inference_totals=None):
    model_version = None
    next_model_check = 0.0
    loader = prefetch_batches if selfplay else infer_data_loader
    with closing(loader(client, batch_size)) as batches:
        for states, action_offsets, action_ids in batches:
            if not selfplay:
                # 评估直接使用当前训练模型，保留 FP32 权重。
                with torch.autocast(device.type, dtype=dtype, enabled=dtype == torch.bfloat16):
                    probabilities, values = infer(model, states, action_offsets, action_ids, device, dtype)
            else:
                if time.monotonic() >= next_model_check:
                    model_version = update_model(model, model_version)
                    next_model_check = time.monotonic() + cfg.MODEL_CHECK_INTERVAL_SECONDS
                probabilities, values = infer(model, states, action_offsets, action_ids, device, dtype)
            # 一次回传所有局面价值，再接上同序的合法动作概率，均为 float32。
            response = torch.cat((values, probabilities)).cpu().numpy()
            client.write_frame(response.tobytes())
            if inference_totals is not None:
                with inference_totals.get_lock():
                    inference_totals[0] += 1
                    inference_totals[1] += len(states)


def run(config: cfg.InferenceConfig, device, dtype, options: cfg.RunConfig, stopping, inference_totals):
    from network import PolicyValueNet

    # Ctrl+C 由训练主进程处理，保存完成后统一关闭子进程。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    options.apply()
    try:
        with UnixSocketClient(config.socket) as client:
            model = PolicyValueNet().to(device=device, dtype=dtype, memory_format=torch.channels_last).eval()
            serve(model, client, device, dtype, config.batch_size, selfplay=True,
                  inference_totals=inference_totals)
    except ConnectionError:
        if not stopping.is_set():
            raise
