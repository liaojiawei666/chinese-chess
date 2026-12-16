from unittest.mock import patch
import struct

import pytest

import config as cfg
from supervised import policy, replay
from chess_engine import TrainData
from position import POSITION


def test_teacher():
    assert policy([("a0a1", "mate", 3), ("a0b0", "cp", 100)], 30) == [(7362, 1)]
    assert policy([("a0a1", "mate", -4), ("a0b0", "mate", -1)], 30) == [(7362, 1)]
    p, q = policy([("a0a1", "cp", 30), ("a0b0", "cp", 0)], 30)
    assert p[1] == pytest.approx(0.73105858)
    assert p[1] + q[1] == pytest.approx(1)


def test_supervised_then_live(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TRAIN_BATCH_SIZE", 1)
    monkeypatch.setattr(cfg, "MIRROR_PROBABILITY", 0)
    positions = b"".join(POSITION.pack(bytes(90), side, 0, 0, *([0]*12), 1)
                         + struct.pack("<H", 9) for side in [-1, 1])
    with patch("supervised.replay_positions", return_value=positions):
        samples = list(replay([('{"winner":"red","moves":["a","b"]}', '[0,0]')],
                              [struct.pack("<Hf", 9, 1)]))
    path = tmp_path / "frames"
    frame = b"".join(samples)
    path.write_bytes(struct.pack("<I", len(frame)) + frame)
    buffer = TrainData(1, 1, 1, 1, 0, 3, path, mix=(1., .25, 2))
    assert [buffer.next_train_batch()[3].item() for _ in range(2)] == [0, 2]
    assert buffer.next_train_batch() is None and not buffer.finished
    assert buffer.received_samples == 2
