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


def test_arena_tracks_previous_and_best_across_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    puzzles = Mock()
    monkeypatch.setattr(evaluation, "run_puzzles", puzzles)
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(evaluation, "PolicyValueNet", lambda: torch.nn.Linear(1, 1))
    monkeypatch.setattr(cfg, "LOG_DIR", tmp_path / "events")
    opponents = []

    def match(current, device, dtype, config, previous):
        assert not current.training and not previous.training
        assert current.weight.item() == step
        opponents.append((previous.weight.item(), len(config.endgames)))
        values = [0] if step == 20 else [1, 1, 0, -1]
        return [dict(value=values[i % len(values)]) for i in range(len(config.endgames))]

    monkeypatch.setattr(evaluation, "evaluate", match)
    monkeypatch.setattr(cfg, "EVALUATION_INTERVAL", 15)
    monkeypatch.setattr(cfg, "ARENA_INTERVAL", 10)
    for step in [10, 15, 20, 30]:
        with torch.no_grad():
            model.weight.fill_(step)
        evaluation.atomic_save(model.state_dict(), evaluation.snapshot_path(step))
        evaluation.evaluate_snapshot(Mock(validation=None), "reinforcement", step, "cpu", torch.float32)
        if step == 10:
            assert not opponents
            assert (tmp_path / "best.pt").exists()
    assert opponents == [(10, 256), (20, 128), (10, 128)]
    assert [call.args[1] for call in puzzles.call_args_list] == [15, 30]
    assert len(list((tmp_path / "snapshots").glob("*.pt"))) == 4
    reports = sorted((tmp_path / "arena").glob("*.json"))
    assert len(reports) == 3
    report = json.loads(reports[-1].read_text())
    assert report["previous_step"] == 20
    assert report["total"] == dict(wins=128, draws=64, losses=64, score=0.625)
    assert [g["model_side"] for g in report["games"][:2]] == ["red", "black"]
    assert report["opponent_best_step"] == 10 and report["best_step"] == 30
    assert len({game["opening_id"] for game in report["games"]}) == 128
    assert torch.load(tmp_path / "best.pt", weights_only=True)["weight"].item() == 30

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(cfg.LOG_DIR / "eval")).Reload()
    for tag in ("previous_score", "best_score"):
        assert [(x.step, x.value) for x in events.Scalars("arena/" + tag)] == [(20, .5), (30, .625)]
    assert [x.value for x in events.Scalars("arena/best_step")] == [10, 10, 30]
    assert [x.value for x in events.Scalars("arena/promoted")] == [0, 1]


def test_background_submission_uses_snapshot_without_waiting(tmp_path, monkeypatch):
    from concurrent.futures import Future

    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    pool = Mock()
    pending = Future()
    pool.submit.return_value = pending
    factory = Mock(return_value=nullcontext(pool))
    monkeypatch.setattr(evaluation, "ThreadPoolExecutor", factory)
    options = cfg.RunConfig()
    model = torch.nn.Linear(1, 1)
    with evaluation.background_evaluation(options, "cpu", torch.float32) as submit:
        submit(model, 400)
        assert factory.call_args.kwargs["max_workers"] == 1
        pool.submit.assert_called_once_with(
            evaluation.evaluate_snapshot, options, cfg.TRAINING_PHASE.get(), 400, "cpu", torch.float32
        )
        assert not pending.done()
        saved = torch.load(evaluation.snapshot_path(400), weights_only=True)
        torch.testing.assert_close(saved["weight"], model.weight)
        with torch.no_grad():
            model.weight.add_(1)
        assert not torch.equal(saved["weight"], model.weight)
        pending.set_result(None)


def test_reserved_positions_and_queue(tmp_path, monkeypatch):
    import arena_openings as book
    from split_supervised import mirror
    from train_data import TrainData
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    keys = book.prepare(cfg.RunConfig(max_samples=50_000_000))
    assert len(keys) == 2 * (128 + 1024)
    TrainData(excluded=keys)
    used = set()
    for i in range(2, 18):
        rows = book.select(i * cfg.ARENA_INTERVAL)
        assert rows == book.select(i * cfg.ARENA_INTERVAL)
        for half in (rows[:64], rows[64:]):
            assert sum(r["kind"] == "dynamic" for r in half) == 32
        for row in rows:
            key = book.position(row)
            assert key in keys and mirror(key) in keys
            if row["kind"] == "dynamic":
                assert key not in used
                used.add(key)
    assert len(used) == 1024


def test_arena_keys_match_native_replay_and_legacy_split():
    import arena_openings as book
    from generate_openings import START, replay_positions
    from position import POSITION
    row = book.fixed()[0]
    packed = replay_positions([dict(fen=START, moves=row["moves"])], supervised=True)
    offset = 0
    for move in row["moves"]:
        count = POSITION.unpack_from(packed, offset)[-1]
        offset += POSITION.size + 2 * count
    assert offset == len(packed)
    # 起始局面红方总能选择这条样例中的首着，验证原生红方编码。
    start = book.position(dict(fen=START))
    assert start == packed[:91] == book.sample_key(start[:90] + b"\0")


def test_teacher_excludes_reserved_positions_and_mirrors(tmp_path):
    import arena_openings as book
    from split_supervised import mirror, write_frame
    from train_data import TrainData, ReplayConfig
    from sample_data import row
    opening = book.fixed()[0]
    key = book.position(opening)
    path = tmp_path / "teacher.bin"
    with path.open("wb") as stream:
        write_frame(stream, [key + row(1)[91:], mirror(key) + row(1)[91:], row(1)])
    data = TrainData(supervised=path, excluded=book.exclusions([opening]),
                     replay=ReplayConfig(8, 1, 1, 1., 0., 8))
    with data:
        assert len(list(data)) == 1
    assert data.received_samples == 1


def test_default_budget_requests_extra_openings(tmp_path, monkeypatch):
    import arena_openings as book
    import generate_openings
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    extend = Mock()
    monkeypatch.setattr(generate_openings, "extend_queue", extend)
    book.prepare(cfg.RunConfig())
    assert extend.call_args.args[-1] == 896
