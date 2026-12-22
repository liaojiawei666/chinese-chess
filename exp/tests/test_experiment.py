import torch

from exp.model import MoveTransformer
from exp.dataset import BOS


def test_no_future_leakage():
    torch.manual_seed(1)
    model = MoveTransformer(length=3, dim=16, encoder_layers=1).eval()
    boards = torch.randint(15, (1, 3, 90))
    sides = torch.tensor([[-1, 1, -1]])
    moves = torch.tensor([[BOS, 123, 456]])
    legal = torch.ones(1, 3, 8100, dtype=torch.bool)
    legal[:, :, 0] = False
    with torch.no_grad():
        full = model(boards, sides, moves, legal)
        prefix = model(boards[:, :2], sides[:, :2], moves[:, :2], legal[:, :2])
    torch.testing.assert_close(full[:, :2], prefix, atol=1e-5, rtol=1e-5)
    assert full.softmax(-1)[..., 0].eq(0).all()


def test_windows_shift_and_reset():
    from exp.dataset import action, collate, windows

    rows = [(1, 0, "h2e2"), (1, 1, "h9g7"), (1, 2, "h0g2"), (2, 0, "h2e2")]
    chunks = list(windows(rows, 2))
    boards, sides, history, legal, targets = collate(chunks)
    assert history.tolist() == [[BOS, action("h2e2")], [action("h9g7"), 0], [BOS, 0]]
    assert targets.tolist() == [[6367, action("h9g7")], [action("h0g2"), -100], [6367, -100]]
    assert legal[0, 0, 6367] and not legal[1, 1].any()
    assert boards[0, 0, 70] == 6 and boards[0, 1, 70] == 0


def test_hybrid_features_match_engine():
    import struct
    from unittest.mock import Mock

    from chess_engine import unpack_samples
    from data.position import state_to_features
    from exp.dataset import action
    from exp.match import Match, hybrid_inputs

    game = Match(Mock(), [], "red", None)
    history = []
    for move in ["h2e2", "h9g7", "b2b9", "a9b9"]:
        game.position()
        board = game.history[-1][0]
        side = -1 if game.game.side_to_move == "red" else 1
        clock = [0, 1, 2, 0][len(history)]
        row = struct.pack("<90sbBB", bytes(board), side, clock, len(history))
        row += b"".join(history).ljust(18, b"\0")
        row += struct.pack("<HHHff", 1, action(move), action(move), 1.0, 0.0)
        states, *_ = unpack_samples([row], None)
        expected = state_to_features(states, torch.device("cpu"), torch.float32)
        torch.testing.assert_close(hybrid_inputs([game], "cpu"), expected)
        history.insert(0, struct.pack("<HB", action(move), board[action(move) % 90]))
        game.play(move)
