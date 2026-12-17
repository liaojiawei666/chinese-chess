import json
import math
import signal

import pytest
import torch

import config as cfg
import train
from checkpoint import atomic_save, load_checkpoint, save_model
from network import PolicyValueNet
from sample_data import row, write_frame
from train_data import ReplayConfig, TrainData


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
    monkeypatch.setattr(cfg, "MODEL_SYNC_INTERVAL", 2)
    monkeypatch.setattr(cfg, "CHECKPOINT_INTERVAL", 2)
    path = tmp_path / "samples"
    with path.open("wb") as out:
        for sample in (row(1), row(0), row(-1), row(1)):
            write_frame(out, [sample])
    model = PolicyValueNet(blocks=1, channels=8)
    initial = model.policy_head.origin.weight.detach().clone()
    for limit in (3, 4):
        options = cfg.RunConfig(
            run_name="run",
            runs_dir=tmp_path,
            supervised=path,
            stable_supervised_ratio=1.0,
            blocks=1,
            channels=8,
            train_batch_size=2,
            max_samples=limit,
            snapshot_interval=2,
        )
        train.train(model, torch.device("cpu"), torch.float32, options)
        assert not torch.equal(initial, model.policy_head.origin.weight)
        weights = torch.load(options.model_dir / "model.pt", weights_only=True)
        torch.testing.assert_close(weights, model.state_dict())
        assert (options.model_dir / "snapshots/00000002.pt").exists()
        restored = PolicyValueNet(blocks=1, channels=8)
        optimizer = torch.optim.AdamW(restored.parameters())
        replay = TrainData(supervised=path, replay=ReplayConfig(5, 2, 2, 2, 0, limit))
        assert load_checkpoint(restored, optimizer, replay, options.model_dir) == limit
        assert replay.received_samples == limit
        torch.testing.assert_close(restored.state_dict(), model.state_dict())
        assert all(state["step"].item() == limit for state in optimizer.state.values())


def test_snapshot_and_validation_during_training(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MIN_REPLAY_SIZE", 2)
    train_path = tmp_path / "train.bin"
    val_path = tmp_path / "val.bin"
    with train_path.open("wb") as out:
        write_frame(out, [row(1), row(-1)])
    with val_path.open("wb") as out:
        write_frame(out, [row(1), row(0)])

    model = PolicyValueNet(blocks=1, channels=8)
    options = cfg.RunConfig(
        run_name="run",
        runs_dir=tmp_path,
        supervised=train_path,
        validation=val_path,
        stable_supervised_ratio=1.0,
        blocks=1,
        channels=8,
        train_batch_size=2,
        max_samples=2,
        snapshot_interval=2,
    )
    train.train(model, torch.device("cpu"), torch.float32, options)
    assert model.training
    snapshot = options.model_dir / "snapshots/00000002.pt"
    assert snapshot.exists()
    torch.testing.assert_close(torch.load(snapshot, weights_only=True), model.state_dict())

    val_log = (options.log_dir / "validation.log").read_text().strip()
    assert "step=2" in val_log
    metrics = json.loads(val_log.split("step=2 ", 1)[1])
    assert metrics["samples"] == 2
    assert math.isfinite(metrics["loss"])


def test_atomic_save_preserves_open_reader(tmp_path):
    model = torch.nn.Linear(1, 1)
    save_model(model, tmp_path)
    initial = model.weight.detach().clone()
    with (tmp_path / "model.pt").open("rb") as reader:
        with torch.no_grad():
            model.weight.add_(1)
        save_model(model, tmp_path)
        old = torch.load(reader, weights_only=True)
        torch.testing.assert_close(old["weight"], initial)
    new = torch.load(tmp_path / "model.pt", weights_only=True)
    torch.testing.assert_close(new["weight"], model.weight)


def test_failed_save_preserves_checkpoint(tmp_path, monkeypatch):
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


def test_interrupt_saves_completed_step(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MIN_REPLAY_SIZE", 1)
    path = tmp_path / "samples"
    with path.open("wb") as out:
        write_frame(out, [row(1, 1)])

    def interrupt_step(*args):
        signal.raise_signal(signal.SIGINT)
        return torch.tensor(1.0), torch.tensor(0.0)

    options = cfg.RunConfig(
        run_name="run",
        runs_dir=tmp_path,
        supervised=path,
        stable_supervised_ratio=1.0,
        train_batch_size=1,
        max_samples=4,
    )
    monkeypatch.setattr(train, "train_step", interrupt_step)
    train.train(torch.nn.Linear(1, 1), torch.device("cpu"), torch.float32, options)
    saved = torch.load(options.model_dir / "checkpoint.pt", weights_only=True)
    assert saved["global_step"] == 1
    line = (options.log_dir / "loss.log").read_text()
    assert "step=1 session_games=0 samples=1/" in line
    assert "progress=" in line and "lr=" in line
    assert "loss=1.0000 policy_loss=1.0000 wdl_loss=0.0000" in line


def test_learning_rate_warmup_and_cosine_decay():
    mid = (cfg.MIN_LEARNING_RATE + cfg.LEARNING_RATE) / 2
    assert math.isclose(train.learning_rate(0, 10_000), cfg.MIN_LEARNING_RATE)
    assert math.isclose(train.learning_rate(100, 10_000), mid)
    assert math.isclose(train.learning_rate(200, 10_000), cfg.LEARNING_RATE)
    assert math.isclose(train.learning_rate(5100, 10_000), mid)
    assert math.isclose(train.learning_rate(10_000, 10_000), cfg.MIN_LEARNING_RATE)
    assert math.isclose(train.learning_rate(10_001, 10_000), cfg.MIN_LEARNING_RATE)
