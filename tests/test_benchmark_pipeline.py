from pathlib import Path

import pytest

from sample_data import row, write_frame


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_pipeline
    return benchmark_pipeline


def test_supervised_only(benchmark, tmp_path):
    path = tmp_path / "data.bin"
    with path.open("wb") as out:
        for _ in range(5):
            write_frame(out, [row(1), row(1)])
    original = path.read_bytes()
    args = benchmark.parse_args(["supervised", "--data", str(path), "--train-batch", "2",
                                 "--replay-buffer", "3", "--total-samples", "4"])
    data = benchmark.make_data(args)
    assert not data.needs_selfplay
    with data:
        for _ in range(4):
            states, *_ = next(data)
            assert (states[:, -2] == 1).all()
    assert data.finished and data.received_samples == 4
    assert data.stats().supervised_sampled == data.stats().sampled_samples == 8
    assert path.read_bytes() == original


def test_reinforcement_only(benchmark):
    args = benchmark.parse_args(["reinforcement", "--data", "missing.bin"])
    data = benchmark.make_data(args)
    assert data.needs_selfplay and data.stats().supervised_ratio == 0
    with pytest.raises(ValueError, match="selfplay requires"), data:
        pass


def test_replay_too_small(benchmark):
    with pytest.raises(SystemExit):
        benchmark.parse_args(["reinforcement", "--replay-buffer", "64", "--train-batch", "128"])


def test_reinforcement_limits(benchmark):
    parse = benchmark.parse_args
    assert parse(["reinforcement"]).seconds == 60
    assert parse(["reinforcement", "--seconds", "3"]).seconds == 3
    assert parse(["reinforcement", "--total-samples", "512"]).seconds is None
    with pytest.raises(SystemExit):
        parse(["reinforcement", "--seconds", "5", "--total-samples", "512"])
    with pytest.raises(SystemExit):
        parse(["supervised", "--seconds", "5"])


def test_moves_count_real_plies_before_game_ends(benchmark):
    from dataclasses import asdict
    import numpy as np
    from chess_engine import Selfplay

    config = benchmark.cfg.RunConfig(parallel_games=1, simulations=4, fast_simulations=4, infer_batch_size=1)
    engine = Selfplay(asdict(config.selfplay()))
    try:
        for _ in range(12):
            batch = engine.next_inference_batch()
            if engine.moves_played:
                break
            n = len(batch.action_ids)
            batch.complete(np.zeros(1, np.float32), np.full(n, 1 / n, np.float32))
        assert engine.moves_played == 1
    finally:
        engine.stop()
