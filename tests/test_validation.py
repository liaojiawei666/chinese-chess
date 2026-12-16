import math
import struct

import pytest
import torch

import config as cfg
from position import STATE
from split_supervised import games, mirror, samples, write_frame
from validate import validate


def sample(value=1, ply=0):
    history = [0] * (2 * (cfg.HISTORY - 1))
    data = STATE.pack(bytes(90), -1, 0, ply, *history)
    return data + struct.pack("<HHHHff", 2, 1, 2, 2, 1., value)


@pytest.mark.parametrize("red", [0, 255])
def test_validation_loss(tmp_path, red):
    class Model:
        def __call__(self, features):
            policy = torch.zeros(len(features), cfg.ACTION_SIZE)
            policy[:, 5] = 1e4  # 非法走法不参与归一化
            policy[:, 2] = math.log(3)
            wdl = torch.tensor([[math.log(2), 0., 0.]]).expand(len(features), -1)
            return policy, wdl

    path = tmp_path / "validation.bin"
    with path.open("wb") as out:
        first = bytearray(sample())
        first[cfg.SQUARES] = red
        write_frame(out, [first])
        write_frame(out, [sample(ply=1), sample(-1)])
    assert [len(g) for g in games(path)] == [2, 1]
    result = validate(Model(), path, torch.device("cpu"), batch_size=2)
    assert result["samples"] == 3
    assert result["policy_loss"] == pytest.approx(-math.log(.75))
    assert result["wdl_loss"] == pytest.approx(4 * math.log(2) / 3)
    assert result["top1"] == 1
    assert cfg.parse_args(["--validation", str(path)]).validation == path
    with pytest.raises(SystemExit):
        cfg.parse_args(["--supervised", str(path), "--validation", str(path)])


def test_invalid_frame_and_mirror(tmp_path):
    board = bytes(range(91))
    assert mirror(board)[0] == 8 and mirror(board)[-1] == 90
    assert mirror(mirror(board)) == board
    path = tmp_path / "broken.bin"
    path.write_bytes(struct.pack("<I", 10) + b"x")
    with pytest.raises(ValueError):
        list(samples(path))


def test_split_keeps_entire_games_and_filters_shared_boards(tmp_path):
    from split_supervised import split
    path = tmp_path / "source.bin"
    # 每局开局相同，后续局面唯一。让一局跨越两帧。
    with path.open("wb") as out:
        for i in range(600):
            write_frame(out, [sample()])
            board = i.to_bytes(2, "little") + b"\x01"
            write_frame(out, [board + sample(ply=1)[3:]])
    target = tmp_path / "split"
    split(path, target)
    train = list(games(target / "train.bin"))
    valid = list(samples(target / "validation.bin"))
    assert all(len(game) == 2 for game in train)
    assert len(train) + len(valid) == 600
    assert all(row[92] == 1 for row in valid)
    boards = {bytes(row[:91]) for game in train for row in game}
    assert all(bytes(row[:91]) not in boards and mirror(bytes(row[:91])) not in boards for row in valid)


def test_supervised_long_no_capture_history():
    import numpy as np
    from position import decode_state

    row = bytearray(sample())
    row[91] = 162
    state = np.empty((cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH), np.int8)
    decode_state(row, 0, state)
    assert (state[-1] == cfg.NO_CAPTURE_DRAW_MOVES).all()
