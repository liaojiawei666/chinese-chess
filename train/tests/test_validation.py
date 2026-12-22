import math
from pathlib import Path
import struct

from chess_engine import unpack_samples
import pytest
import torch

import config as cfg
from model.weights import model_payload
from model import HybridPolicyValueNet, PolicyValueNet
from sample_data import STATE, write_frame
from training.validation import iter_samples, load_model, validate


@pytest.fixture
def split_mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import split_supervised
    return split_supervised


def sample(value=1, ply=0):
    history = [0] * (2 * (cfg.HISTORY - 1))
    data = STATE.pack(bytes(90), -1, 0, ply, *history)
    return data + struct.pack("<HHHHff", 2, 1, 2, 2, 1.0, value)


def test_validation_loss_and_load_model(tmp_path):
    class Model:
        def __call__(self, features):
            policy = torch.zeros(len(features), cfg.ACTION_SIZE)
            policy[:, 5] = 1e4  # 非法走法不参与归一化
            policy[:, 2] = math.log(3)
            wdl = torch.tensor([[math.log(2), 0.0, 0.0]]).expand(len(features), -1)
            return policy, wdl

    path = tmp_path / "validation.bin"
    with path.open("wb") as out:
        write_frame(out, [sample()])
        write_frame(out, [sample(ply=1), sample(-1)])
    result = validate(Model(), path, torch.device("cpu"), batch_size=2)
    assert result["samples"] == 3
    assert result["policy_loss"] == pytest.approx(-math.log(0.75))
    assert result["wdl_loss"] == pytest.approx(4 * math.log(2) / 3)
    assert result["top1"] == 1
    assert cfg.parse_args(["reinforcement", "--validation", str(path)]).validation == path
    with pytest.raises(SystemExit):
        cfg.parse_args(["supervised", "--data", str(path), "--validation", str(path)])

    # 验证 load_model 从快照与断点的配置恢复自定义网络尺寸。
    small = PolicyValueNet(blocks=2, channels=16)
    snap_path = tmp_path / "snap.pt"
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(model_payload(small), snap_path)
    torch.save({**model_payload(small), "global_step": 5}, ckpt_path)
    for weight_path in (snap_path, ckpt_path):
        loaded = load_model(weight_path, torch.device("cpu"))
        assert len(loaded.residual_blocks) == 2
        assert loaded.input_block[0].out_channels == 16
        torch.testing.assert_close(loaded.state_dict(), small.state_dict())

    hybrid = HybridPolicyValueNet(blocks=4, channels=16)
    hybrid_snap = tmp_path / "hybrid_snap.pt"
    hybrid_ckpt = tmp_path / "hybrid_ckpt.pt"
    torch.save(model_payload(hybrid), hybrid_snap)
    torch.save({**model_payload(hybrid), "global_step": 7}, hybrid_ckpt)
    for weight_path in (hybrid_snap, hybrid_ckpt):
        loaded = load_model(weight_path, torch.device("cpu"))
        assert isinstance(loaded, HybridPolicyValueNet)
        assert len(loaded.blocks) == 4
        assert loaded.input_block[0].out_channels == 16
        torch.testing.assert_close(loaded.state_dict(), hybrid.state_dict())


def test_invalid_frame_and_mirror(tmp_path, split_mod):
    board = bytes(range(91))
    assert split_mod.mirror(board)[0] == 8 and split_mod.mirror(board)[-1] == 90
    assert split_mod.mirror(split_mod.mirror(board)) == board
    path = tmp_path / "broken.bin"
    path.write_bytes(struct.pack("<I", 10) + b"x")
    with pytest.raises(ValueError):
        list(iter_samples(path))
    with pytest.raises(ValueError):
        list(split_mod.samples(path))


def test_split_keeps_entire_games_and_filters_shared_boards(tmp_path, split_mod):
    path = tmp_path / "source.bin"
    # 每局开局相同，后续局面唯一。让一局跨越两帧。
    with path.open("wb") as out:
        for i in range(600):
            write_frame(out, [sample()])
            board = i.to_bytes(2, "little") + b"\x01"
            write_frame(out, [board + sample(ply=1)[3:]])
    target = tmp_path / "split"
    split_mod.split(path, target)
    train_games = list(split_mod.games(target / "train.bin"))
    valid = list(split_mod.samples(target / "validation.bin"))
    assert all(len(game) == 2 for game in train_games)
    assert len(train_games) + len(valid) == 600
    assert all(r[92] == 1 for r in valid)
    boards = {bytes(r[:91]) for game in train_games for r in game}
    assert all(
        bytes(r[:91]) not in boards and split_mod.mirror(bytes(r[:91])) not in boards
        for r in valid
    )


def test_supervised_long_no_capture_history():
    row_bytes = bytearray(sample())
    row_bytes[91] = 162
    states, *_ = unpack_samples([bytes(row_bytes)])
    assert (states[0, -1] == cfg.NO_CAPTURE_DRAW_MOVES).all()
