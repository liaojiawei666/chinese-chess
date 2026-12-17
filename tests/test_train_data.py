from threading import Event

import numpy as np
import pytest

import config as cfg
from sample_data import row, write_frame
from train_data import ReplayConfig, TrainData


def test_supervised_iteration_and_resume(tmp_path):
    path = tmp_path / "samples"
    with path.open("wb") as out:
        write_frame(out, [row(1)])
        write_frame(out, [row(0)])
    params = ReplayConfig(1, 1, 1, 1, 0, 2)
    with TrainData(supervised=path, replay=params) as data:
        assert next(data)[3].tolist() == [0]
        snapshot = data.snapshot()
    restored = TrainData(supervised=path, replay=params)
    restored.restore(snapshot)
    assert restored.snapshot() == snapshot
    with restored:
        assert [batch[3].item() for batch in restored] == [1]
    assert restored.stats().inference_batches == 0
    assert restored.finished


def test_callback_timeout_and_stop():
    entered, release, stopping = Event(), Event(), Event()
    config = cfg.RunConfig(parallel_games=1, simulations=4, fast_simulations=4, infer_batch_size=1).selfplay()

    def predict(states, offsets, actions):
        assert states.shape == (1, 9, 10, 9)
        assert offsets.tolist() == [0, len(actions)]
        entered.set()
        assert release.wait(5)
        return np.zeros(1, np.float32), np.full(len(actions), 1 / len(actions), np.float32)

    with TrainData(selfplay=config, predict=predict, stopping=stopping) as data:
        try:
            assert entered.wait(5)
            assert data.next_batch(timeout=0.01) is None
            assert not data.finished
            stopping.set()
            assert list(data) == []
        finally:
            release.set()
    assert data.stats().inference_positions >= 1


def test_inference_failure_reaches_training_thread():
    def fail(*arrays):
        raise ValueError("predict failed")

    config = cfg.RunConfig(parallel_games=1, simulations=4, fast_simulations=4, infer_batch_size=1).selfplay()
    with pytest.raises(ValueError, match="predict failed"):
        with TrainData(selfplay=config, predict=fail) as data:
            data.next_batch(timeout=5)
