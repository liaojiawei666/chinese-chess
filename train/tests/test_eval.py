import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


def load_eval_module():
    path = Path(__file__).resolve().parents[1] / "scripts/eval.py"
    spec = importlib.util.spec_from_file_location("eval_main", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def eval_mod():
    return load_eval_module()


def test_puzzle_move_limit_and_difficulty_ranges(eval_mod):
    for moves, expected in [(9, 18), (30, 60), (31, 60), (50, 60), (51, 61), (73, 83)]:
        assert eval_mod.puzzle_move_limit(moves) == expected

    ranges = dict(eval_mod.difficulty_ranges(512))
    assert ranges == {
        "easy": slice(0, 171),
        "medium": slice(171, 342),
        "hard": slice(342, 512),
    }


def test_eval_returns_games_after_inference_drains(eval_mod):
    pytest.importorskip("chess_eval")
    import platform
    import torch

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("bundled Pikafish executable requires Linux x86_64")

    class Model(torch.nn.Module):
        def forward(self, features):
            return features.new_zeros((len(features), 8100)), features.new_zeros((len(features), 3))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from inference import Predictor
    predictor = Predictor(Model(), device, torch.float32)
    predictor.prepare()
    case = {
        "fen": "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w",
        "model_side": "red",
        "max_moves": 2,
    }
    games = eval_mod.run_eval(
        predictor, [case] * 3, simulations=4, pikafish_nodes=10,
        parallel_games=2, batch_size=2, pikafish_threads=1, move_limit_loss=False,
    )
    assert len(games) == 3
    assert all(len(game["moves"]) == 2 for game in games)


def test_summarize_games(eval_mod):
    stats = eval_mod.summarize_games([
        {"value": 1},
        {"value": 1},
        {"value": 0},
        {"value": -1},
    ])
    assert stats == {
        "games": 4,
        "wins": 2,
        "draws": 1,
        "losses": 1,
        "solve_rate": 0.5,
        "score": 0.625,
    }


def test_parse_args_subcommands(eval_mod):
    puzzles = eval_mod.parse_args(["puzzles", "w.pt", "--limit", "10", "--save"])
    assert puzzles.command == "puzzles"
    assert puzzles.weights == Path("w.pt")
    assert puzzles.limit == 10
    assert puzzles.save is True
    assert puzzles.simulations == 512
    assert puzzles.nodes == 10_000

    pikafish = eval_mod.parse_args(["pikafish", "w.pt", "--nodes", "50", "200", "--openings", "8"])
    assert pikafish.command == "pikafish"
    assert pikafish.nodes == [50, 200]
    assert pikafish.openings == 8
    assert pikafish.simulations == 128


def test_cmd_puzzles_report_and_difficulty_breakdown(eval_mod, tmp_path, monkeypatch):
    puzzles_file = tmp_path / "puzzles.json"
    puzzles_file.write_text(
        json.dumps([{"fen": "4k4/9/9/9/9/9/9/9/9/4K4 w", "answer_moves": 5} for _ in range(512)]),
        encoding="utf-8",
    )
    output_file = tmp_path / "report.json"

    predictor = Mock()
    monkeypatch.setattr(eval_mod, "prepare_predictor", lambda _: predictor)

    def fake_run_eval(pred, cases, **kwargs):
        assert pred is predictor
        assert len(cases) == 512
        assert kwargs["move_limit_loss"] is True
        values = [1] * 171 + [1] * 100 + [0] * 71 + [-1] * 170
        return [{"value": v, "reason": "checkmate", "moves": ["a0a1"]} for v in values]

    monkeypatch.setattr(eval_mod, "run_eval", fake_run_eval)
    args = eval_mod.parse_args(["puzzles", "w.pt", "--puzzles", str(puzzles_file), "--output", str(output_file)])
    report = eval_mod.cmd_puzzles(args)

    assert report["total"]["wins"] == 271
    assert report["by_difficulty"]["easy"]["solve_rate"] == pytest.approx(1.0)
    assert report["by_difficulty"]["medium"]["solve_rate"] == pytest.approx(100 / 171)
    assert report["by_difficulty"]["hard"]["solve_rate"] == pytest.approx(0.0)
    assert output_file.exists()
    saved = json.loads(output_file.read_text(encoding="utf-8"))
    assert saved["mode"] == "puzzles" and len(saved["games"]) == 512


def test_cmd_pikafish_reuses_one_predictor(eval_mod, tmp_path, monkeypatch):
    book_file = tmp_path / "openings.json"
    book_file.write_text(
        json.dumps([{"fen": f"fen_{i}"} for i in range(4)]),
        encoding="utf-8",
    )
    output_file = tmp_path / "pikafish.json"

    predictor = Mock()
    prep = Mock(return_value=predictor)
    monkeypatch.setattr(eval_mod, "prepare_predictor", prep)


    def fake_run_eval(pred, cases, **kwargs):
        assert pred is predictor
        assert kwargs["move_limit_loss"] is False
        assert len(cases) == 6
        assert [c["model_side"] for c in cases] == ["red", "black"] * 3
        return [{"value": 1 if c["model_side"] == "red" else 0, "reason": "checkmate", "moves": []} for c in cases]

    monkeypatch.setattr(eval_mod, "run_eval", fake_run_eval)

    args = eval_mod.parse_args([
        "pikafish", "w.pt",
        "--book", str(book_file),
        "--openings", "3",
        "--nodes", "100", "500",
        "--output", str(output_file),
    ])
    report = eval_mod.cmd_pikafish(args)

    assert prep.call_count == 1
    assert report["equivalent_nodes"] == {"above": 500}
    assert [tier["nodes"] for tier in report["tiers"]] == [100, 500]
    assert report["tiers"][0]["red"]["score"] == 1.0
    assert report["tiers"][0]["black"]["score"] == 0.5
    assert report["tiers"][0]["total"]["score"] == 0.75
    assert output_file.exists()


def test_eval_releases_input_and_stops_on_invalid_prediction(eval_mod, monkeypatch):
    import torch

    session = Mock()
    from inference.buffer import InferInputBuffer
    batch = InferInputBuffer(1, pin_memory=False)._batch(0, 7, 1, 2)
    batch.legal_action_counts.fill_(2)
    session.next_infer_input_batch.side_effect = [batch, None]
    monkeypatch.setitem(sys.modules, "chess_eval", Mock(Eval=Mock(return_value=session)))

    predict = Mock(device=torch.device("cpu"), return_value=(torch.zeros(1), torch.zeros(1)))

    with pytest.raises(ValueError, match="invalid inference response length"):
        eval_mod.run_eval(
            predict, [{}], simulations=1, pikafish_nodes=1, parallel_games=1,
            batch_size=1, pikafish_threads=1, move_limit_loss=False,
        )
    session.release_input.assert_called_once_with(7)
    session.submit_output.assert_not_called()
    session.stop.assert_called_once()


def test_node_rating_and_elo(eval_mod):
    def rate(*points):
        return eval_mod.estimate_nodes([{"nodes": n, "total": {"score": s}} for n, s in points])

    assert rate((400, .25), (100, .75)) == {"estimate": 200}
    assert rate((100, .7), (200, .5), (400, .3)) == {"estimate": 200}
    assert rate((100, .7), (400, .6)) == {"above": 400}
    assert rate((100, .4), (400, .3)) == {"below": 100}
    assert rate((100, .5), (400, .5)) == {"ambiguous": True}
    assert rate((100, .3), (400, .7)) == {"ambiguous": True}
    assert eval_mod.relative_elo(.5) == 0
    assert eval_mod.relative_elo(1) is None


def test_arena_uses_both_models_and_swaps_sides(eval_mod, monkeypatch, tmp_path):
    pytest.importorskip("chess_eval")
    import torch

    class Uniform:
        device = torch.device("cpu")

        def __init__(self):
            self.calls = 0

        def __call__(self, batch):
            self.calls += 1
            counts = batch.legal_action_counts.long()
            return torch.zeros(len(counts)), torch.repeat_interleave(1 / counts, counts)

    models = {Path("a"): Uniform(), Path("b"): Uniform()}
    monkeypatch.setattr(eval_mod, "prepare_predictor", lambda path: models[path])
    output = tmp_path / "arena.json"
    args = eval_mod.parse_args(["arena", "a", "b", "--openings", "2", "--simulations", "2",
                                "--parallel-games", "2", "--batch-size", "2", "--max-moves", "3",
                                "--output", str(output)])
    report = eval_mod.cmd_arena(args)
    assert all(model.calls > 0 for model in models.values())
    assert [game["model_side"] for game in report["games"]] == ["red", "black"] * 2
    assert all(len(game["moves"]) == 3 for game in report["games"])
    assert report["total"]["draws"] == 4
    assert report["relative_elo"] == 0
    assert json.loads(output.read_text()) == report


def test_arena_failed_predictor_stops_other_port(eval_mod):
    pytest.importorskip("chess_eval")

    import torch
    fail = Mock(device=torch.device("cpu"), side_effect=ValueError("model failed"))

    case = {"fen": json.loads(eval_mod.DEFAULT_OPENINGS.read_text())[0]["fen"],
            "model_side": "red", "max_moves": 3}
    with pytest.raises(ValueError, match="model failed"):
        eval_mod.run_eval(fail, [case], opponent=fail, simulations=2, parallel_games=1, batch_size=1)
