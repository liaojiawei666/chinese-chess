import numpy as np
import torch

import config as cfg


def state_to_features(
    states: np.ndarray | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    *,
    non_blocking: bool = False,
) -> torch.Tensor:
    """先传输紧凑的 int8 棋盘，再在目标设备上展开网络输入。"""
    state_tensor = (
        states.to(device, non_blocking=non_blocking)
        if isinstance(states, torch.Tensor)
        else torch.from_numpy(states).to(device, non_blocking=non_blocking)
    )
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
        device=device,
        dtype=dtype,
        memory_format=torch.channels_last,
    )
    planes = features[:, :-2].unflatten(1, (cfg.HISTORY, 2 * cfg.PIECE_TYPES))
    torch.eq(piece_history.unsqueeze(2), piece_ids.view(1, 1, -1, 1, 1), out=planes)
    features[:, -2:-1].copy_(side_to_move)
    features[:, -1:].copy_(no_capture_plies).div_(cfg.NO_CAPTURE_DRAW_MOVES)
    return features
