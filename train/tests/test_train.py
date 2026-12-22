import json
import math
import signal

import pytest
import torch

import config as cfg
from training import trainer as train
from training.step import learning_rate, policy_loss
from training.checkpoint import load_checkpoint
from model.weights import atomic_save, model_payload
from model import HybridPolicyValueNet, PolicyValueNet, build_model
from sample_data import row, write_frame
from data.supervised import SupervisedLoader


def test_policy_loss_ignores_illegal_logits():
    logits = torch.tensor([[0.0, 100.0, 0.0, 0.0]], requires_grad=True)
    legal = torch.tensor([[True, False, True, True]])
    targets = torch.tensor([[0.75, 0.0, 0.25, 0.0]])
    loss = policy_loss(logits, legal, targets)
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
    for limit in (2, 4):
        options = cfg.RunConfig(
            run_name="run",
            runs_dir=tmp_path,
            supervised=path,
            blocks=1,
            channels=8,
            train_batch_size=2,
            epochs=limit // 2,
        )
        train.Trainer(model, torch.device("cpu"), torch.float32, options).run()
        assert not torch.equal(initial, model.policy_head.origin.weight)
        weights = torch.load(options.model_dir / "model.pt", weights_only=True)
        torch.testing.assert_close(weights["model"], model.state_dict())
        assert (options.model_dir / f"snapshots/{limit:08d}.pt").exists()
        restored = PolicyValueNet(blocks=1, channels=8)
        optimizer = torch.optim.AdamW(restored.parameters())
        replay = SupervisedLoader(path, 2, options.epochs)
        assert load_checkpoint(restored, optimizer, replay, options.model_dir) == limit
        assert replay.received_samples == limit * 2
        torch.testing.assert_close(restored.state_dict(), model.state_dict())
        assert all(state["step"].item() == limit for state in optimizer.state.values())


def test_snapshot_and_validation_during_training(tmp_path, monkeypatch):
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
        blocks=1,
        channels=8,
        train_batch_size=2,
    )
    train.Trainer(model, torch.device("cpu"), torch.float32, options).run()
    assert model.training
    snapshot = options.model_dir / "snapshots/00000001.pt"
    assert snapshot.exists()
    torch.testing.assert_close(torch.load(snapshot, weights_only=True)["model"], model.state_dict())

    val_entry = json.loads((options.log_dir / "validation.jsonl").read_text().strip())
    assert val_entry["step"] == 1
    assert val_entry["samples"] == 2
    assert math.isfinite(val_entry["loss"])


def test_atomic_save_preserves_open_reader(tmp_path):
    model = torch.nn.Linear(1, 1)
    atomic_save(model.state_dict(), tmp_path / "model.pt")
    initial = model.weight.detach().clone()
    with (tmp_path / "model.pt").open("rb") as reader:
        with torch.no_grad():
            model.weight.add_(1)
        atomic_save(model.state_dict(), tmp_path / "model.pt")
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
        train_batch_size=1,
        epochs=4,
    )
    monkeypatch.setattr(train, "train_step", interrupt_step)
    train.Trainer(PolicyValueNet(blocks=1, channels=8), torch.device("cpu"), torch.float32, options).run()
    saved = torch.load(options.model_dir / "checkpoint.pt", weights_only=True)
    assert saved["global_step"] == 1
    entry = json.loads((options.log_dir / "loss.jsonl").read_text().splitlines()[0])
    assert entry["step"] == 1 and entry["session_games"] == 0
    assert entry["received_samples"] == 1 and entry["loss"] == 1.0
    assert entry["policy_loss"] == 1.0 and entry["wdl_loss"] == 0.0


def test_init_weights_warm_start_and_resume_precedence(tmp_path, monkeypatch):
    data_path = tmp_path / "samples"
    with data_path.open("wb") as out:
        write_frame(out, [row(1), row(-1)])

    init_model = PolicyValueNet(blocks=1, channels=8)
    with torch.no_grad():
        for p in init_model.parameters():
            p.fill_(0.25)

    state_path = tmp_path / "init_state.pt"
    ckpt_path = tmp_path / "init_ckpt.pt"
    torch.save(model_payload(init_model), state_path)
    torch.save({**model_payload(init_model), "global_step": 99}, ckpt_path)

    for weight_path in (state_path, ckpt_path):
        fresh = PolicyValueNet(blocks=1, channels=8)
        options = cfg.RunConfig(
            run_name=f"warm-{weight_path.stem}",
            runs_dir=tmp_path,
            supervised=data_path,
            init_weights=weight_path,
            blocks=1,
            channels=8,
            train_batch_size=1,
        )
        # 跳过真实更新，验证进入训练前加载的权重来自 init_weights。
        monkeypatch.setattr(train, "train_step", lambda *args: (torch.tensor(0.5), torch.tensor(0.5)))
        train.Trainer(fresh, torch.device("cpu"), torch.float32, options).run()
        torch.testing.assert_close(fresh.state_dict(), init_model.state_dict())

    # 已有 checkpoint.pt 续训时，忽略 --init-weights。
    other = PolicyValueNet(blocks=1, channels=8)
    with torch.no_grad():
        for p in other.parameters():
            p.fill_(0.75)
    other_path = tmp_path / "other.pt"
    torch.save(model_payload(other), other_path)

    resumed = PolicyValueNet(blocks=1, channels=8)
    options = cfg.RunConfig(
        run_name="warm-init_state",
        runs_dir=tmp_path,
        supervised=data_path,
        init_weights=other_path,
        blocks=1,
        channels=8,
        train_batch_size=1,
    )
    train.Trainer(resumed, torch.device("cpu"), torch.float32, options).run()
    torch.testing.assert_close(resumed.state_dict(), init_model.state_dict())


def test_learning_rate_warmup_and_cosine_decay():
    mid = (cfg.MIN_LEARNING_RATE + cfg.LEARNING_RATE) / 2
    assert math.isclose(learning_rate(0 / 10_000), cfg.MIN_LEARNING_RATE)
    assert math.isclose(learning_rate(100 / 10_000), mid)
    assert math.isclose(learning_rate(200 / 10_000), cfg.LEARNING_RATE)
    assert math.isclose(learning_rate(5100 / 10_000), mid)
    assert math.isclose(learning_rate(10_000 / 10_000), cfg.MIN_LEARNING_RATE)
    assert math.isclose(learning_rate(10_001 / 10_000), cfg.MIN_LEARNING_RATE)


def test_hybrid_training_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CHECKPOINT_INTERVAL", 2)
    path = tmp_path / "samples"
    with path.open("wb") as out:
        for sample in (row(1), row(0), row(-1), row(1)):
            write_frame(out, [sample])

    model = build_model(cfg.ModelConfig("hybrid", blocks=2, channels=8))
    initial_bias = model.blocks[1].rel_pos_bias_table.detach().clone()
    options = cfg.RunConfig(
        run_name="hybrid-run",
        runs_dir=tmp_path,
        supervised=path,
        arch="hybrid",
        blocks=2,
        channels=8,
        train_batch_size=2,
    )
    train.Trainer(model, torch.device("cpu"), torch.float32, options).run()
    assert not torch.equal(initial_bias, model.blocks[1].rel_pos_bias_table)

    restored = HybridPolicyValueNet(blocks=2, channels=8)
    optimizer = torch.optim.AdamW(restored.parameters())
    replay = SupervisedLoader(path, 2, options.epochs)
    assert load_checkpoint(restored, optimizer, replay, options.model_dir) == 2
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
