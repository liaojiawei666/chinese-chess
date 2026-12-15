import math

import numpy as np
import torch

import config as cfg
import train
from checkpoint import load_checkpoint, update_model
from network import PolicyValueNet
from train_sample import ReplayBuffer


def test_policy_loss_ignores_illegal_logits():
    logits = torch.tensor([[0.0, 100.0, 0.0, 0.0]], requires_grad=True)
    legal = torch.tensor([[True, False, True, True]])
    targets = torch.tensor([[0.75, 0.0, 0.25, 0.0]])
    loss = train.policy_loss(logits, legal, targets)
    torch.testing.assert_close(loss, torch.tensor(math.log(3)))
    loss.backward()
    assert logits.grad[0, 1] == 0
    assert logits.grad[0, 3] > 0


def test_training_publishes_initial_periodic_and_final_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(cfg, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(cfg, "LOG_INTERVAL", 1)
    monkeypatch.setattr(cfg, "MODEL_PUBLISH_INTERVAL", 2)
    monkeypatch.setattr(cfg, "HIDDEN_CHANNELS", 8)
    monkeypatch.setattr(cfg, "RESIDUAL_BLOCKS", 1)
    states = np.zeros((3, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH), np.int8)
    states[:, -2] = [1]
    legal = np.zeros((3, cfg.ACTION_SIZE), bool)
    legal[:, [1, 90]] = True
    targets = np.zeros_like(legal, dtype=np.float32)
    targets[:, 1] = 1
    batch = states, legal, targets, np.arange(3, dtype=np.int64)
    inference_model = PolicyValueNet()

    monkeypatch.setattr(cfg, "CHECKPOINT_INTERVAL", 2)
    monkeypatch.setattr(cfg, "MAX_SAMPLES", 10)

    def batches(socket_path, replay):
        version = update_model(inference_model)
        assert version is not None
        replay.add_batch([memoryview(b"a")] * 6)
        yield batch
        yield batch
        assert update_model(inference_model, version) != version
        saved = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
        assert (saved["global_step"], saved["replay_buffer"]["received_samples"]) == (2, 6)
        replay.add_batch([memoryview(b"b")] * 2)
        yield batch

    monkeypatch.setattr(train, "train_data_loader", batches)
    model = PolicyValueNet()
    initial = model.policy_head.origin.weight.detach().clone()
    train.train(model, torch.device("cpu"), torch.float32, "test.sock")
    assert not torch.equal(initial, model.policy_head.origin.weight)
    assert update_model(inference_model) is not None
    torch.testing.assert_close(inference_model.state_dict(), model.state_dict())

    restored = PolicyValueNet()
    optimizer = torch.optim.AdamW(restored.parameters())
    replay = ReplayBuffer()
    assert load_checkpoint(restored, optimizer, replay) == 3
    assert replay.received_samples == 8
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
    assert all(state["step"].item() == 3 for state in optimizer.state.values())

    def resumed_batches(socket_path, replay):
        assert replay.max_samples == 10
        assert replay.received_samples == 8
        assert replay.samples == [b"a"] * 6 + [b"b"] * 2
        replay.add_batch([memoryview(b"x")] * 3)
        yield from ()

    monkeypatch.setattr(train, "train_data_loader", resumed_batches)
    train.train(PolicyValueNet(), torch.device("cpu"), torch.float32, "test.sock")
    assert load_checkpoint(restored, optimizer, replay) == 3
    assert replay.received_samples == 10
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint.pt", "logs", "model.pt"]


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

    def batches(socket_path, replay):
        replay.add_batch([memoryview(b"x")])
        yield None
        raise AssertionError("评估中断后不应继续训练")

    def interrupt(model, step):
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(train, "train_data_loader", batches)
    monkeypatch.setattr(train, "train_step", lambda *args: (torch.tensor(1.), torch.tensor(0.)))
    train.train(torch.nn.Linear(1, 1), torch.device("cpu"), torch.float32, "test.sock", interrupt)
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert (saved["global_step"], saved["replay_buffer"]["received_samples"]) == (1, 1)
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
