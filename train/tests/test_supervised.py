from pathlib import Path
import struct
from unittest.mock import patch

import pytest

import config as cfg
from sample_data import POSITION, write_frame
from data.supervised import SupervisedLoader


@pytest.fixture
def sup_mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import supervised
    return supervised


def test_teacher(sup_mod):
    assert sup_mod.policy([("a0a1", "mate", 3), ("a0b0", "cp", 100)], 30) == [(7362, 1)]
    assert sup_mod.policy([("a0a1", "mate", -4), ("a0b0", "mate", -1)], 30) == [(7362, 1)]
    p, q = sup_mod.policy([("a0a1", "cp", 30), ("a0b0", "cp", 0)], 30)
    assert p[1] == pytest.approx(0.73105858)
    assert p[1] + q[1] == pytest.approx(1)


def test_supervised_labels(tmp_path, monkeypatch, sup_mod):
    monkeypatch.setattr(cfg, "TRAIN_BATCH_SIZE", 1)
    monkeypatch.setattr(cfg, "MIRROR_PROBABILITY", 0)
    positions = b"".join(
        POSITION.pack(bytes(90), side, 0, 0, *([0] * 12), 1) + struct.pack("<H", 9)
        for side in [-1, 1]
    )
    with patch.object(sup_mod, "replay_positions", return_value=positions):
        samples = list(
            sup_mod.replay(
                [('{"winner":"red","moves":["a","b"]}', "[0,0]")],
                [struct.pack("<Hf", 9, 1)],
            )
        )
    path = tmp_path / "frames"
    with path.open("wb") as stream:
        write_frame(stream, samples)
    loader = SupervisedLoader(path, 1)
    assert sorted(batch.values.item() for batch in loader) == [0, 2]
    assert loader.finished and loader.received_samples == 2
