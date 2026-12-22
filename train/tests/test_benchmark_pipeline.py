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
    for _ in range(2):
        states, *_ = data.next_train_batch()
        assert (states[:, -2] == 1).all()
    assert data.finished and data.received_samples == 4
    assert data.sampled_samples == 4
    assert path.read_bytes() == original


def test_reinforcement_only(benchmark):
    args = benchmark.parse_args(["reinforcement", "--data", "missing.bin"])
    assert args.parallel_games == 4096
    assert benchmark.parse_args(["reinforcement", "--infer-batch", "512"]).parallel_games == 2048
    with pytest.raises(ValueError, match="selfplay requires"):
        benchmark.make_data(args)
    data = benchmark.make_data(args, lambda n: None)
    assert data.next_train_batch(timeout=0) is None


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
    from inference.buffer import InferInputBuffer, InferOutputBuffer
    from chess_engine import Selfplay

    config = benchmark.cfg.RunConfig(parallel_games=1, simulations=4, fast_simulations=4, infer_batch_size=1)
    engine = Selfplay(
        asdict(config.selfplay()),
        InferInputBuffer(1, pin_memory=False),
        InferOutputBuffer(1, pin_memory=False),
    )
    try:
        for _ in range(12):
            batch = engine.next_infer_input_batch()
            if engine.stats()["moves"]:
                break
            engine.release_input(batch.batch_id)
            output = engine.acquire_output(batch.batch_id)
            output.values.zero_()
            output.legal_probs.fill_(1 / len(batch.legal_actions))
            engine.submit_output(batch.batch_id)
        assert engine.stats()["moves"] == 1
    finally:
        engine.stop()
