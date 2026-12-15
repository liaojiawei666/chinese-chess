import numpy as np
import pytest

import config as cfg
from inference import decode_states_python
from position import STATE


def test_rust_decoder_matches_python_on_reused_buffer():
    decoder = pytest.importorskip("chess_decode")
    board = bytearray(cfg.SQUARES)
    board[20] = 4
    # 当前棋子从 10 移到 20，并吃掉了编号 9 的棋子。
    capture = STATE.pack(bytes(board), 1, 0, 1, 10 * cfg.SQUARES + 20, 9, *([0] * 10))
    initial = STATE.pack(bytes(board), 0, 119, 0, *([0] * 12))
    shape = (2, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH)
    expected = np.full(shape, 99, np.int8)
    actual = expected.copy()
    for encoded in (capture + initial, initial + capture):
        decode_states_python(encoded, expected)
        decoder.decode_states(np.frombuffer(encoded, np.uint8), actual)
        assert actual.tobytes() == expected.tobytes()


def test_prefetch_keeps_current_batch_and_unblocks_reader_on_close():
    import struct
    from threading import Event
    from unittest.mock import Mock
    from inference import prefetch_batches

    waiting, stopped = Event(), Event()
    def frame(piece):
        state = STATE.pack(bytes([piece]) * 90, 0, 0, 0, *([0] * 12))
        return struct.pack("<3I", 1, 0, 0) + state

    frames = iter([frame(1), frame(2)])
    def read():
        data = next(frames, None)
        if data is None:
            waiting.set()
            assert stopped.wait(2)
        return data

    client = Mock()
    client.read_frame.side_effect = read
    client.stop_reading.side_effect = stopped.set
    batches = prefetch_batches(client, 2)
    first = next(batches)[0]
    second = next(batches)[0]
    assert waiting.wait(2)
    assert not np.shares_memory(first, second)
    assert first[0, 0, 0, 0] == 1
    assert second[0, 0, 0, 0] == 2
    batches.close()
    assert stopped.is_set()
