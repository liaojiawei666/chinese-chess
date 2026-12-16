import numpy as np
import chess_engine as decoder

import config as cfg
from position import decode_state
from position import STATE


def test_rust_decoder_matches_python_on_reused_buffer():
    board = bytearray(cfg.SQUARES)
    board[20] = 4
    # 当前棋子从 10 移到 20，并吃掉了编号 9 的棋子。
    capture = STATE.pack(bytes(board), 1, 0, 1, 10 * cfg.SQUARES + 20, 9, *([0] * 10))
    initial = STATE.pack(bytes(board), -1, 255, 0, *([0] * 12))
    shape = (2, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH)
    expected = np.full(shape, 99, np.int8)
    actual = expected.copy()
    for encoded, sides in [(capture + initial, [1, -1]), (initial + capture, [-1, 1])]:
        for i, state in enumerate(expected):
            decode_state(encoded, i * STATE.size, state)
        decoder.decode_states(np.frombuffer(encoded, np.uint8), actual)
        assert np.all(actual[:, -2, 0, 0] == sides)
        assert actual.tobytes() == expected.tobytes()
