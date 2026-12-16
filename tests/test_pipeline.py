from dataclasses import asdict

import numpy as np
import pytest
import torch
from chess_engine import TrainData

import config as cfg
from evaluation import arena_config, evaluate
from inference import ModelUpdates
from network import PolicyValueNet
from split_supervised import write_frame
from sample_data import row
from train import train


def test_snapshot_is_independent_and_latest_wins():
    source = torch.nn.Linear(1, 1)
    target = torch.nn.Linear(1, 1)
    updates = ModelUpdates()
    with torch.no_grad():
        for value in [1, 2]:
            source.weight.fill_(value)
            updates.publish(source)
        source.weight.fill_(3)
    updates.apply(target)
    assert target.weight.item() == 2


def test_selfplay_response_lifecycle():
    config = cfg.RunConfig(parallel_games=1, simulations=4, infer_batch_size=1)
    engine = TrainData(1, 1, 1, 1, 0, 10)
    engine.start(asdict(config.selfplay()))
    try:
        batch = engine.next_inference_batch()
        values = np.zeros(1, np.float32)
        n = len(batch.action_ids)
        policy = np.full(n, 1 / n, np.float32)
        with pytest.raises(ValueError, match="invalid inference response length"):
            batch.complete(values, policy[:-1])
        batch.complete(values, policy)
        with pytest.raises(RuntimeError, match="already completed"):
            batch.complete(values, policy)
        pending = engine.next_inference_batch()
    finally:
        engine.stop()

    # 推理线程可能在主线程停止自对弈后才完成最后一批。
    n = len(pending.action_ids)
    pending.complete(values, np.full(n, 1 / n, np.float32))
    engine.stop()


def test_arena_through_pyo3(monkeypatch):
    monkeypatch.setattr(cfg, "HIDDEN_CHANNELS", 8)
    monkeypatch.setattr(cfg, "RESIDUAL_BLOCKS", 1)
    config = arena_config()
    config.endgames = config.endgames[:2]
    for case in config.endgames:
        case.max_moves = 2
    config.player.num_simulations = 1
    model = PolicyValueNet()
    results = evaluate(model, torch.device("cpu"), torch.float32, config, PolicyValueNet())
    assert model.training
    assert len(results) == 2
    assert all(len(game["moves"]) == 2 for game in results)


def test_mixed_through_pyo3(tmp_path, monkeypatch):
    path = tmp_path / "samples"
    with path.open("wb") as out:
        write_frame(out, [row(1)])
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(cfg, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(cfg, "MAX_SAMPLES", 3)
    monkeypatch.setattr(cfg, "TRAIN_BATCH_SIZE", 1)
    monkeypatch.setattr(cfg, "MIN_REPLAY_SIZE", 1)
    monkeypatch.setattr(cfg, "MODEL_PUBLISH_INTERVAL", 1)
    monkeypatch.setattr(cfg, "LOG_INTERVAL", 1)
    monkeypatch.setattr(cfg, "HIDDEN_CHANNELS", 8)
    monkeypatch.setattr(cfg, "RESIDUAL_BLOCKS", 1)
    options = cfg.RunConfig(supervised=path, max_samples=3, mix_transition_samples=2, parallel_games=2, simulations=1, infer_batch_size=2)
    config = options.selfplay()
    config.train_sample_batch_size = 2
    options.selfplay = lambda: config
    train(PolicyValueNet(), torch.device("cpu"), torch.float32, options)
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert saved["global_step"] == 6
    replay = TrainData(3, 1, 1, 2, 0, 3, path, mix=(1., .25, 2))
    replay.restore(saved["replay_buffer"])
    assert replay.finished and len(replay) == 3
    log = (cfg.LOG_DIR / "loss.log").read_text()
    assert "phase=mixed" in log and "target=25.00%" in log
    assert replay.selfplay_samples == 2 and replay.supervised_ratio == .25
    assert replay.supervised_sampled == 2


def test_inference_failure_stops_engine(tmp_path, monkeypatch):
    import pytest
    import inference

    def fail(*args):
        raise ValueError("inference failed")

    monkeypatch.setattr(inference, "infer", fail)
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(cfg, "LOG_DIR", tmp_path / "logs")
    options = cfg.RunConfig(max_samples=256, parallel_games=1, simulations=1, infer_batch_size=1)
    with pytest.raises(ValueError, match="inference failed"):
        train(torch.nn.Linear(1, 1), torch.device("cpu"), torch.float32, options)
