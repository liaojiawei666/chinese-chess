import json
from contextlib import nullcontext
from unittest.mock import Mock

import torch

import config as cfg
import evaluation


def test_arena_openings_and_search():
    config = evaluation.arena_config()
    assert len(config.endgames) == 256
    for red, black in zip(config.endgames[::2], config.endgames[1::2], strict=True):
        assert red.fen == black.fen
        assert (red.winner, black.winner) == ("red", "black")
        assert red.max_moves == black.max_moves == 256
    assert config.player.num_simulations == 128
    assert config.player.temperature == config.player.min_temperature == 0
    assert config.player.dirichlet_fraction == config.player.min_dirichlet_fraction == 0


def test_arena_uses_previous_snapshot_after_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    puzzles = Mock()
    monkeypatch.setattr(evaluation, "run_puzzles", puzzles)
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(evaluation, "PolicyValueNet", lambda: torch.nn.Linear(1, 1))
    writer = Mock()
    monkeypatch.setattr(evaluation, "SummaryWriter", lambda **kwargs: nullcontext(writer))
    opponents = []

    def match(current, device, dtype, config, previous):
        assert not current.training and not previous.training
        assert current.weight.item() == step
        opponents.append(previous.weight.item())
        return [dict(value=v) for v in [1, 1, 0, -1] * 64]

    monkeypatch.setattr(evaluation, "evaluate", match)
    monkeypatch.setattr(cfg, "EVALUATION_INTERVAL", 15)
    monkeypatch.setattr(cfg, "ARENA_INTERVAL", 10)
    for step in [10, 15, 20, 30]:
        with torch.no_grad():
            model.weight.fill_(step)
        evaluation.atomic_save(model.state_dict(), evaluation.snapshot_path(step))
        evaluation.evaluate_snapshot(Mock(), "reinforcement", step, "cpu", torch.float32)
        if step == 10:
            assert not opponents
            assert not (tmp_path / "arena").exists()
    assert opponents == [15, 20]
    assert [call.args[1] for call in puzzles.call_args_list] == [15, 30]
    assert len(list((tmp_path / "snapshots").glob("*.pt"))) == 4
    reports = sorted((tmp_path / "arena").glob("*.json"))
    assert len(reports) == 2
    report = json.loads(reports[-1].read_text())
    assert report["previous_step"] == 20
    assert report["total"] == dict(wins=128, draws=64, losses=64, score=0.625)
    assert [g["model_side"] for g in report["games"][:2]] == ["red", "black"]
    writer.add_scalar.assert_any_call("arena/score", 0.625, 30)


def test_background_submission_uses_snapshot_without_waiting(tmp_path, monkeypatch):
    from concurrent.futures import Future

    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    pool = Mock()
    pending = Future()
    pool.submit.return_value = pending
    factory = Mock(return_value=nullcontext(pool))
    monkeypatch.setattr(evaluation, "ProcessPoolExecutor", factory)
    options = cfg.RunConfig()
    model = torch.nn.Linear(1, 1)
    with evaluation.background_evaluation(options, "cpu", torch.float32) as submit:
        submit(model, 400)
        assert factory.call_args.kwargs["max_workers"] == 1
        pool.submit.assert_called_once_with(
            evaluation.evaluate_snapshot, options, cfg.TRAINING_PHASE, 400, "cpu", torch.float32
        )
        assert not pending.done()
        saved = torch.load(evaluation.snapshot_path(400), weights_only=True)
        torch.testing.assert_close(saved["weight"], model.weight)
        with torch.no_grad():
            model.weight.add_(1)
        assert not torch.equal(saved["weight"], model.weight)
        pending.set_result(None)
