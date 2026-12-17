from dataclasses import asdict

import numpy as np
import pytest
import torch
from chess_engine import Selfplay

import config as cfg
from inference import ModelUpdates
from network import PolicyValueNet
from sample_data import row, write_frame
from train import train
from train_data import MixConfig, ReplayConfig, TrainData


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
    config = cfg.RunConfig(parallel_games=1, simulations=4, fast_simulations=4, infer_batch_size=1)
    engine = Selfplay(asdict(config.selfplay()))
    try:
        assert set(engine.stats()) == {
            "games",
            "moves",
            "finished_moves",
            "red_wins",
            "black_wins",
            "draws",
        }
        batch = engine.next_inference_batch()
        assert not hasattr(batch, "model_id")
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


def test_mixed_through_pyo3(tmp_path, monkeypatch):
    path = tmp_path / "samples"
    with path.open("wb") as out:
        write_frame(out, [row(1)])
    monkeypatch.setattr(cfg, "MIN_REPLAY_SIZE", 1)
    monkeypatch.setattr(cfg, "MODEL_SYNC_INTERVAL", 1)
    monkeypatch.setattr(cfg, "LOG_INTERVAL", 1)
    options = cfg.RunConfig(
        run_name="run",
        runs_dir=tmp_path,
        supervised=path,
        blocks=1,
        channels=8,
        train_batch_size=1,
        max_samples=3,
        mix_transition_samples=2,
        parallel_games=2,
        simulations=1,
        fast_simulations=1,
        infer_batch_size=2,
    )
    config = options.selfplay()
    config.train_sample_batch_size = 2
    options.selfplay = lambda: config
    train(PolicyValueNet(blocks=1, channels=8), torch.device("cpu"), torch.float32, options)
    saved = torch.load(options.model_dir / "checkpoint.pt", weights_only=True)
    assert saved["global_step"] == 6
    replay = TrainData(
        supervised=path,
        replay=ReplayConfig(3, 1, 1, 2, 0, 3),
        mix=MixConfig(1.0, 0.25, 2),
    )
    replay.restore(saved["replay_buffer"])
    assert replay.finished and len(replay) == 3
    log = (options.log_dir / "loss.log").read_text()
    assert "phase=mixed" in log and "target=25.00%" in log
    selfplay_log = (options.log_dir / "selfplay.log").read_text()
    assert all(
        field in selfplay_log for field in ("avg_moves=", "red_win=", "black_win=", "draw=")
    )
    stats = replay.stats()
    assert stats.selfplay_samples == 2 and stats.supervised_ratio == 0.25
    assert stats.supervised_sampled == 2


def test_inference_failure_stops_engine(tmp_path, monkeypatch):
    import inference

    def fail(*args):
        raise ValueError("inference failed")

    monkeypatch.setattr(inference, "infer", fail)
    options = cfg.RunConfig(
        run_name="run",
        runs_dir=tmp_path,
        max_samples=256,
        parallel_games=1,
        simulations=1,
        fast_simulations=1,
        infer_batch_size=1,
    )
    with pytest.raises(ValueError, match="inference failed"):
        train(torch.nn.Linear(1, 1), torch.device("cpu"), torch.float32, options)
