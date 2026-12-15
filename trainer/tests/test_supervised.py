from contextlib import contextmanager
from unittest.mock import patch
import struct

import pytest

import config as cfg
from supervised import policy, replay
from train_sample import SampleSource, ReplayBuffer, train_data_loader, load_supervised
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
                         + struct.pack("<H", 9) for side in [0, 1])
    with patch("supervised.subprocess.check_output", return_value=positions):
        samples = list(replay([('{"winner":"red","moves":["a","b"]}', '[0,0]')],
                              [struct.pack("<Hf", 9, 1)]))
    path = tmp_path / "frames"
    frame = b"".join(samples)
    path.write_bytes(struct.pack("<I", len(frame)) + frame)
    buffer = ReplayBuffer(capacity=1, min_size=1, reuse_ratio=1)
    resumed = ReplayBuffer(capacity=1, min_size=1)
    load_supervised(path, resumed, 1)
    assert resumed.samples == [samples[1][2:]]

    @contextmanager
    def live():
        assert buffer.received_samples == 2
        yield "live.sock"

    with patch("train_sample.UnixSocketClient") as client:
        conn = client.return_value.__enter__.return_value
        conn.read_frame.return_value = samples[0]
        loader = train_data_loader(SampleSource(live, path), buffer)
        try:
            assert [next(loader)[3].item() for _ in range(3)] == [0, 2, 0]
        finally:
            loader.close()
