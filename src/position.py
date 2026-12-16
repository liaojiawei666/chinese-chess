import struct

import numpy as np
import torch

import config as cfg

# struct 格式：< 表示小端序，无对齐填充。B、H、I 分别对应 Rust 的 u8、u16、u32。
STATE = struct.Struct(
    f"<{cfg.SQUARES}s"  # board_bytes          棋盘的 90 个字节
    "b"  # side_to_move         行棋方，红 -1，黑 1
    "B"  # no_capture_plies  连续未吃子步数
    "B"  # recent_move_count    有效历史着数
    + "HB" * (cfg.HISTORY - 1)  # *recent_moves：动作编号和被吃棋子
)
# 训练样本与离线复盘在状态后附加合法动作数和动作列表。
POSITION = struct.Struct(STATE.format + "H")


def action_id(move: str) -> int:
    def square(file, rank):
        return (cfg.HEIGHT - 1 - int(rank)) * cfg.WIDTH + ord(file) - ord("a")

    return square(*move[:2]) * cfg.SQUARES + square(*move[2:])


def decode_state(data, offset, state):
    board_bytes, side_to_move, no_capture_plies, recent_move_count, *recent_moves = (
        STATE.unpack_from(data, offset)
    )
    # 第 0 帧是当前棋盘，之后每帧回退一步，缺少的历史帧补零。
    piece_history = state[: cfg.HISTORY]
    piece_history[recent_move_count + 1 :].fill(0)
    piece_history[0].flat[:] = np.frombuffer(board_bytes, np.uint8)
    for step in range(recent_move_count):
        action, captured_piece = recent_moves[2 * step : 2 * step + 2]
        start, end = divmod(action, cfg.SQUARES)
        current = piece_history[step]
        previous = piece_history[step + 1]
        previous[:] = current
        previous.flat[start] = current.flat[end]
        previous.flat[end] = captured_piece

    if side_to_move not in (cfg.RED, cfg.BLACK):
        raise ValueError("invalid side to move")
    state[-2].fill(side_to_move)
    # 部分历史棋谱在当前引擎判和后仍有走法，避免未吃子计数超出 int8。
    state[-1].fill(min(no_capture_plies, cfg.NO_CAPTURE_DRAW_MOVES))


def decode_position(data, offset, state, legal_actions):
    """训练和离线复盘使用逐局面格式。"""
    decode_state(data, offset, state)
    offset += STATE.size
    (legal_action_count,) = struct.unpack_from("<H", data, offset)
    offset += 2
    # "<u2" 表示小端无符号 16 位动作编号。
    legal_action_ids = np.frombuffer(data, "<u2", legal_action_count, offset)
    offset += legal_action_count * 2
    legal_actions.fill(False)
    legal_actions[legal_action_ids] = True
    return offset, legal_action_ids


def state_to_features(
    states: np.ndarray, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """先传输紧凑的 int8 棋盘，再在目标设备上展开网络输入。"""
    state_tensor = torch.from_numpy(states).to(device)
    piece_history = state_tensor[:, : cfg.HISTORY]
    side_to_move = state_tensor[:, -2:-1]
    no_capture_plies = state_tensor[:, -1:]

    # 编号 0 表示空位，只有双方的 14 种棋子需要独立平面。
    piece_ids = torch.arange(
        1, 2 * cfg.PIECE_TYPES + 1, device=device, dtype=state_tensor.dtype
    )

    # 直接写入最终布局。前 98 个通道按历史帧、棋子编号排列。
    features = torch.empty(
        (len(states), cfg.INPUT_CHANNELS, cfg.HEIGHT, cfg.WIDTH),
        device=device, dtype=dtype, memory_format=torch.channels_last,
    )
    planes = features[:, :-2].unflatten(1, (cfg.HISTORY, 2 * cfg.PIECE_TYPES))
    torch.eq(piece_history.unsqueeze(2), piece_ids.view(1, 1, -1, 1, 1), out=planes)
    features[:, -2:-1].copy_(side_to_move)
    features[:, -1:].copy_(no_capture_plies).div_(cfg.NO_CAPTURE_DRAW_MOVES)
    return features
