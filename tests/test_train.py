import math

from split_supervised import write_frame
from sample_data import row
import torch

import config as cfg
import train
from checkpoint import load_checkpoint
from network import PolicyValueNet
from chess_engine import TrainData


def test_policy_loss_ignores_illegal_logits():
    logits = torch.tensor([[0.0, 100.0, 0.0, 0.0]], requires_grad=True)
    legal = torch.tensor([[True, False, True, True]])
    targets = torch.tensor([[0.75, 0.0, 0.25, 0.0]])
    loss = train.policy_loss(logits, legal, targets)
    torch.testing.assert_close(loss, torch.tensor(math.log(3)))
    loss.backward()
    assert logits.grad[0, 1] == 0
    assert logits.grad[0, 3] > 0


def test_training_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(cfg, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(cfg, "MODEL_PUBLISH_INTERVAL", 2)
    monkeypatch.setattr(cfg, "CHECKPOINT_INTERVAL", 2)
    monkeypatch.setattr(cfg, "HIDDEN_CHANNELS", 8)
    monkeypatch.setattr(cfg, "RESIDUAL_BLOCKS", 1)
    monkeypatch.setattr(cfg, "TRAIN_BATCH_SIZE", 2)
    path = tmp_path / "samples"
    with path.open("wb") as out:
        write_frame(out, [row(1), row(0), row(-1), row(1)])
    options = cfg.RunConfig(supervised=path, stable_supervised_ratio=1., max_samples=4)
    model = PolicyValueNet()
    initial = model.policy_head.origin.weight.detach().clone()
    for limit in (3, 4):
        monkeypatch.setattr(cfg, "MAX_SAMPLES", limit)
        train.train(model, torch.device("cpu"), torch.float32, options)
        assert not torch.equal(initial, model.policy_head.origin.weight)
        weights = torch.load(tmp_path / "model.pt", weights_only=True)
        torch.testing.assert_close(weights, model.state_dict())
        restored = PolicyValueNet()
        optimizer = torch.optim.AdamW(restored.parameters())
        replay = TrainData(5, 2, 2, 2, 0, limit, path)
        assert load_checkpoint(restored, optimizer, replay) == limit
        assert replay.received_samples == limit
        torch.testing.assert_close(restored.state_dict(), model.state_dict())
        assert all(state["step"].item() == limit for state in optimizer.state.values())


def test_atomic_publish_preserves_open_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    model = torch.nn.Linear(1, 1)
    train.publish_model(model)
    initial = model.weight.detach().clone()
    with (tmp_path / "model.pt").open("rb") as reader:
        with torch.no_grad():
            model.weight.add_(1)
        train.publish_model(model)
        old = torch.load(reader, weights_only=True)
        torch.testing.assert_close(old["weight"], initial)
    new = torch.load(tmp_path / "model.pt", weights_only=True)
    torch.testing.assert_close(new["weight"], model.weight)


def test_failed_save_preserves_checkpoint(tmp_path, monkeypatch):
    import pytest
    from checkpoint import atomic_save

    path = tmp_path / "checkpoint.pt"
    atomic_save({"step": 1}, path)

    def fail(data, temporary):
        temporary.write_bytes(b"incomplete")
        raise OSError("write failed")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        atomic_save({"step": 2}, path)
    assert torch.load(path, weights_only=True) == {"step": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_interrupt_during_evaluation_saves_completed_step(tmp_path, monkeypatch):
    import signal

    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(cfg, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(cfg, "EVALUATION_INTERVAL", 1)

    monkeypatch.setattr(cfg, "TRAIN_BATCH_SIZE", 1)
    monkeypatch.setattr(cfg, "MIN_REPLAY_SIZE", 1)
    path = tmp_path / "samples"
    with path.open("wb") as out:
        write_frame(out, [row(1, 1)])

    def interrupt(model, step):
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(train, "train_step", lambda *args: (torch.tensor(1.), torch.tensor(0.)))
    train.train(torch.nn.Linear(1, 1), torch.device("cpu"), torch.float32, cfg.RunConfig(supervised=path, stable_supervised_ratio=1., max_samples=4), interrupt)
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert saved["global_step"] == 1
    line = (cfg.LOG_DIR / "loss.log").read_text()
    assert "step=1 session_games=0 samples=1/" in line
    assert "progress=" in line and "lr=" in line
    assert "loss=1.0000 policy_loss=1.0000 wdl_loss=0.0000" in line


def test_evaluation_move_limit():
    from evaluation import evaluation_move_limit

    for moves, expected in [(9, 18), (30, 60), (31, 60), (50, 60), (51, 61), (60, 70), (73, 83)]:
        assert evaluation_move_limit(moves) == expected


def test_evaluation_only_selects_red_wins(monkeypatch, tmp_path):
    from evaluation import evaluation_config, evaluation_move_limit

    config = evaluation_config()
    cases = config.endgames
    import json

    assert len(cases) == 512
    assert config.num_parallel_games == config.inference.batch_size == 512
    assert config.player.num_simulations == 512
    assert config.pikafish.threads == 2
    data = json.loads(cfg.ENDGAMES.read_text())
    steps = {c["fen"]: c["mateIn"] for c in data}
    answer_lengths = {c["fen"]: len(c["moves"]) for c in data}
    assert all(c.max_moves == evaluation_move_limit(answer_lengths[c.fen]) for c in cases)
    assert all(1 <= steps[c.fen] <= 5 for c in cases[:171])
    assert all(6 <= steps[c.fen] <= 10 for c in cases[171:342])
    assert all(steps[c.fen] >= 11 for c in cases[342:])
    assert all(case.winner == "red" for case in cases)
    assert len({case.fen for case in cases}) == 512
    monkeypatch.setattr(cfg, "ENDGAMES", tmp_path / "unused.json")
    monkeypatch.setattr(cfg, "EVALUATION_SEED", 123)
    assert cases == evaluation_config().endgames


def test_evaluation_statistics(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    from unittest.mock import Mock
    import evaluation

    writer = Mock()
    monkeypatch.setattr(cfg, "EVALUATION_GAMES", 7)
    monkeypatch.setattr(evaluation, "evaluate", lambda *args: [dict(value=v, moves=["a1a2","b2b3","a2a3"]) for v in (1,1,1,0,1,-1,0)])
    evaluation.run_puzzles(None, 42, writer, None, None)
    writer.add_scalar.assert_any_call("evaluation/solve_rate", 4 / 7, 42)
    writer.add_scalar.assert_any_call("evaluation/easy/solve_rate", 1.0, 42)
    writer.add_scalar.assert_any_call("evaluation/medium/solve_rate", 0.5, 42)
    writer.add_scalar.assert_any_call("evaluation/hard/solve_rate", 0.0, 42)
    writer.add_scalar.assert_any_call("evaluation/draws", 2, 42)
    writer.add_scalar.assert_any_call("evaluation/hard/losses", 1, 42)
    evaluation.run_puzzles(None, 43, writer, None, None)
    evaluation.run_puzzles(None, 43, writer, None, None)
    files = sorted((tmp_path / "evaluations").glob("*.json"))
    reports = [json.loads(path.read_text()) for path in files]
    assert [r["step"] for r in reports] == [42, 43, 43]
    report = reports[-1]
    assert report["step"] == 43 and report["total"]["wins"] == 4
    assert report["games"][0]["mcts_moves"] == ["a1a2","a2a3"]
    assert report["by_difficulty"]["hard"]["losses"] == 1


def test_learning_rate_warmup_and_cosine_decay(monkeypatch):
    monkeypatch.setattr(cfg, "MAX_SAMPLES", 10_000)
    assert math.isclose(train.learning_rate(0), cfg.MIN_LEARNING_RATE)
    assert math.isclose(train.learning_rate(100), 0.00055)
    assert math.isclose(train.learning_rate(200), cfg.LEARNING_RATE)
    assert math.isclose(train.learning_rate(5100), 0.00055)
    assert math.isclose(train.learning_rate(10_000), cfg.MIN_LEARNING_RATE)
    assert math.isclose(train.learning_rate(10_001), cfg.MIN_LEARNING_RATE)


def test_evaluation_disables_exploration():
    player = cfg.EvaluationConfig([]).player
    assert player.temperature == player.min_temperature == 0
    assert player.dirichlet_fraction == player.min_dirichlet_fraction == 0


def test_extended_schedule_keeps_checkpoint_lr(monkeypatch):
    assert cfg.parse_args(["--reset-replay"]).reset_replay
    assert not cfg.parse_args([]).reset_replay
    assert cfg.RunConfig.max_samples == 100_000_000
    monkeypatch.setattr(cfg, "MAX_SAMPLES", 50_000_000)
    old = [train.learning_rate(n) for n in (29_644_205, 30_000_000)]
    monkeypatch.setattr(cfg, "MAX_SAMPLES", 100_000_000)
    assert [train.learning_rate(n) for n in (29_644_205, 30_000_000)] == old
    assert old[-1] > train.learning_rate(50_000_000) > train.learning_rate(99_000_000)
    assert train.learning_rate(100_000_000) == cfg.MIN_LEARNING_RATE
