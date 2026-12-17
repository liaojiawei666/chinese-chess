import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest


def load_eval_module():
    path = Path(__file__).resolve().parents[1] / "eval/main.py"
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
    monkeypatch.setattr(eval_mod, "prepare_predictor", lambda _: (predictor, "cpu"))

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


def test_cmd_pikafish_reuses_predictor_across_tiers(eval_mod, tmp_path, monkeypatch):
    book_file = tmp_path / "openings.json"
    book_file.write_text(
        json.dumps([{"fen": f"fen_{i}"} for i in range(4)]),
        encoding="utf-8",
    )
    output_file = tmp_path / "pikafish.json"

    predictor = Mock()
    prep = Mock(return_value=(predictor, "cpu"))
    monkeypatch.setattr(eval_mod, "prepare_predictor", prep)

    seen_nodes = []

    def fake_run_eval(pred, cases, **kwargs):
        assert pred is predictor
        assert kwargs["move_limit_loss"] is False
        assert len(cases) == 6
        assert [c["model_side"] for c in cases] == ["red", "black"] * 3
        seen_nodes.append(kwargs["pikafish_nodes"])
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

    prep.assert_called_once()
    assert seen_nodes == [100, 500]
    assert len(report["tiers"]) == 2
    assert report["tiers"][0]["red"]["score"] == 1.0
    assert report["tiers"][0]["black"]["score"] == 0.5
    assert report["tiers"][0]["total"]["score"] == 0.75
    assert output_file.exists()
