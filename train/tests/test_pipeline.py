from dataclasses import asdict

import numpy as np
import pytest
from inference.worker import InferenceWorker
import torch
from chess_engine import Selfplay

import config as cfg
from inference.predictor import ModelUpdates
from inference.buffer import InferInputBuffer, InferOutputBuffer
from model import PolicyValueNet
from training.trainer import Trainer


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
    config = cfg.RunConfig(parallel_games=2, simulations=4, fast_simulations=4, infer_batch_size=1)
    inputs = InferInputBuffer(1, capacity=1, pin_memory=False)
    outputs = InferOutputBuffer(1, capacity=1, pin_memory=False)
    settings = config.selfplay()
    settings.inference.input_slots = settings.inference.output_slots = 1
    engine = Selfplay(asdict(settings), inputs, outputs)
    try:
        assert set(engine.stats()) == {
            "games",
            "moves",
            "finished_moves",
            "red_wins",
            "black_wins",
            "draws",
        }
        first = engine.next_infer_input_batch()
        assert first.states.data_ptr() == inputs.states.data_ptr()
        assert first.legal_action_counts.tolist() == [len(first.legal_actions)]
        n = len(first.legal_actions)
        engine.release_input(first.batch_id)
        with pytest.raises(ValueError, match="already released"):
            engine.release_input(first.batch_id)

        second = engine.next_infer_input_batch()
        assert second.states.data_ptr() == first.states.data_ptr()
        assert second.batch_id != first.batch_id
        with pytest.raises(ValueError, match="already released"):
            engine.release_input(first.batch_id)
        with pytest.raises(RuntimeError, match="not ready"):
            engine.submit_output(first.batch_id)
        output = engine.acquire_output(second.batch_id)
        assert output.batch_id == second.batch_id
        assert len(output.legal_probs) == len(second.legal_actions)
        with pytest.raises(RuntimeError, match="already requested"):
            engine.acquire_output(second.batch_id)
        output.values.zero_()
        output.legal_probs.fill_(1 / len(second.legal_actions))
        engine.submit_output(second.batch_id)
        # 下载回填可能先于上传回收线程执行。
        engine.release_input(second.batch_id)
        output = engine.acquire_output(first.batch_id)
        with pytest.raises(RuntimeError, match="completed batch"):
            engine.submit_output(second.batch_id)
        output.values.zero_()
        output.legal_probs.fill_(1 / n)
        engine.submit_output(first.batch_id)
    finally:
        engine.stop()
    assert engine.next_infer_input_batch() is None
    engine.stop()


def test_reinforcement_through_pyo3(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MODEL_SYNC_INTERVAL", 1)
    options = cfg.RunConfig(
        runs_dir=tmp_path, blocks=1, channels=8, train_batch_size=1, min_size=1,
        max_samples=2, parallel_games=2, simulations=1, fast_simulations=1, infer_batch_size=2,
    )
    Trainer(PolicyValueNet(blocks=1, channels=8), torch.device("cpu"), torch.float32, options).run()
    saved = torch.load(options.model_dir / "checkpoint.pt", weights_only=True)
    assert saved["global_step"] == 4
    assert saved["data"]["received"] == 2
    assert len(saved["data"]["rows"]) == 2
    assert (options.log_dir / "selfplay.jsonl").exists()


def test_inference_failure_stops_engine(tmp_path, monkeypatch):
    import inference

    def fail(*args):
        raise ValueError("inference failed")

    monkeypatch.setattr(inference.Predictor, "__call__", fail)
    options = cfg.RunConfig(
        run_name="run",
        runs_dir=tmp_path,
        train_batch_size=1,
        parallel_games=1,
        simulations=1,
        fast_simulations=1,
        infer_batch_size=1,
    )
    with pytest.raises(ValueError, match="inference failed"):
        Trainer(torch.nn.Linear(1, 1), torch.device("cpu"), torch.float32, options).run()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_selfplay_cuda_variable_batches():
    from queue import Queue
    from inference import Predictor

    class Model(torch.nn.Module):
        def forward(self, features):
            logits = torch.arange(cfg.ACTION_SIZE, device=features.device) * 0.01
            return logits.expand(len(features), -1), features[:, :3, 0, 0].float()

    class Engine:
        def __init__(self):
            self.inputs = InferInputBuffer(3, capacity=1)
            self.outputs = InferOutputBuffer(3, capacity=1)
            self.free = Queue()
            self.free.put(0)
            self.output_free = Queue()
            self.output_free.put(0)
            self.sizes = iter(enumerate([3, 1, 2, 3, 1]))
            self.results = {}

        def next_infer_input_batch(self):
            item = next(self.sizes, None)
            if item is None:
                return None
            batch_id, n = item
            batch = self.inputs._batch(self.free.get(timeout=10), batch_id, n, n + 1)
            batch.states.fill_(1 + batch_id % 3)
            batch.legal_action_counts.copy_(torch.tensor([2, 1, 1][:n]))
            batch.legal_actions.copy_(torch.tensor([0, 100, 9, 8][:n + 1]))
            return batch

        def release_input(self, batch_id):
            self.free.put(0)

        def acquire_output(self, batch_id):
            n = [3, 1, 2, 3, 1][batch_id]
            self.output = self.outputs._batch(self.output_free.get(timeout=60), batch_id, n, n + 1)
            return self.output

        def submit_output(self, batch_id):
            assert self.output.batch_id == batch_id
            self.results[batch_id] = self.output.values.clone(), self.output.legal_probs.clone()
            self.output_free.put(0)

        def stop(self):
            pass

    predictor = Predictor(Model(), torch.device("cuda"), torch.float32)
    predictor.prepare()
    engine = Engine()
    InferenceWorker(predictor).run(engine)
    for batch_id, n in enumerate([3, 1, 2, 3, 1]):
        values, probs = engine.results[batch_id]
        expected = [1, 0, -1][batch_id % 3] * (np.e - 1) / (np.e + 2)
        np.testing.assert_allclose(values[:n], expected, atol=1e-5)
        np.testing.assert_allclose(probs[:n + 1], [0.2689414, 0.7310586, 1, 1][:n + 1], atol=1e-5)


def test_selfplay_validates_shared_buffers_before_start():
    config = cfg.RunConfig(infer_batch_size=3).selfplay()
    config.inference.input_slots = config.inference.output_slots = 1
    inputs = InferInputBuffer(3, capacity=1, pin_memory=False)
    outputs = InferOutputBuffer(3, capacity=1, pin_memory=False)
    with pytest.raises(ValueError, match="dimensions"):
        Selfplay(asdict(config), InferInputBuffer(3, capacity=2, pin_memory=False), outputs)

    outputs.storage = outputs.storage[:, :-1]
    with pytest.raises(RuntimeError, match="size or alignment"):
        Selfplay(asdict(config), inputs, outputs)


def test_selfplay_partial_batch_uses_configured_strides():
    config = cfg.RunConfig(parallel_games=2, infer_batch_size=5).selfplay()
    config.inference.input_slots = 2
    config.inference.output_slots = 1
    inputs = InferInputBuffer(5, capacity=2, pin_memory=False)
    outputs = InferOutputBuffer(5, capacity=1, pin_memory=False)
    engine = Selfplay(asdict(config), inputs, outputs)
    try:
        for i in range(8):
            batch = engine.next_infer_input_batch()
            n = len(batch.states)
            m = len(batch.legal_actions)
            assert 0 < n <= 2
            assert batch.legal_action_counts.dtype == torch.int16
            assert batch.legal_action_counts.sum().item() == m
            assert batch.states.data_ptr() == inputs.states[i % 2].data_ptr()
            assert batch.legal_actions.data_ptr() == inputs.actions[i % 2].data_ptr()
            assert torch.all((batch.legal_actions >= 0) & (batch.legal_actions < cfg.ACTION_SIZE))
            probs = torch.repeat_interleave(
                batch.legal_action_counts.float().reciprocal(), batch.legal_action_counts.long()
            )
            engine.release_input(batch.batch_id)
            output = engine.acquire_output(batch.batch_id)
            assert output.values.shape == (n,)
            assert output.legal_probs.data_ptr() == outputs.legal_probs.data_ptr()
            output.values.zero_()
            output.legal_probs.copy_(probs)
            engine.submit_output(batch.batch_id)
    finally:
        engine.stop()
