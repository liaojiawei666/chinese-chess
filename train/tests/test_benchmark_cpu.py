import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_cpu
    return benchmark_cpu


def test_random_outputs(bench):
    gpu = bench.SimulatedGPU(bench.parse_args([]))
    predict = bench.random_predictor(np.random.default_rng(7), gpu)
    states = np.empty((4, 9, 10, 9), np.int8)
    counts = np.array([2, 0, 3, 0], np.int16)
    values, policy = predict(states, counts, np.arange(5))
    assert values.dtype == policy.dtype == np.float32
    assert values.shape == (4,) and np.all(np.abs(values) <= 1)
    assert np.all(policy >= 0)
    np.testing.assert_allclose([policy[:2].sum(), policy[2:].sum()], 1, atol=1e-6)
    assert predict(states, np.zeros(4, np.int16), np.array([]))[1].size == 0


def test_shared_gpu_queue(bench, monkeypatch):
    gpu = bench.SimulatedGPU(bench.parse_args(["--gpu-profile", "3070ti", "--train-batch", "256"]))
    assert gpu.predict_ms(192) == pytest.approx(4.18)
    assert gpu.train_ms == 18.35
    waits = []
    monkeypatch.setattr(bench, "perf_counter", lambda: 10.)
    monkeypatch.setattr(bench, "sleep", waits.append)
    gpu.wait(3)
    gpu.wait(5)
    assert waits == pytest.approx([.003, .008])


def test_latency_overrides(bench):
    gpu = bench.SimulatedGPU(bench.parse_args([
        "--gpu-profile", "3070ti", "--predict-ms", "20", "--train-ms", "0",
    ]))
    assert gpu.predict_ms(512) == 10
    assert gpu.train_ms == 0
    with pytest.raises(SystemExit):
        bench.parse_args(["--predict-ms", "nan"])
