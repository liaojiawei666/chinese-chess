import pytest

from chess_engine import ChessGame, MctsPlayer


def uniform(state, actions):
    assert state.shape == (810,)
    return 0.0, [1.0 / len(actions)] * len(actions)


def test_game_replay():
    game = ChessGame()
    start = game.state()
    assert len(start["board"]) == 90
    assert len(start["legal_moves"]) == 44
    assert game.side_to_move == "red"
    game.apply_move("h2e2")
    assert game.side_to_move == "black"
    assert game.state() == ChessGame(["h2e2"]).state()
    with pytest.raises(ValueError, match="ply 2"):
        game.apply_move("h2e2")
    assert ChessGame().state() == start


def test_search_is_independent_of_previous_position():
    player = MctsPlayer(uniform, simulations=16)
    game = ChessGame(["h2e2"])
    before = game.state()
    proven, edges = player.search(game)
    assert proven is None
    assert edges[0][0] in before["legal_moves"]
    assert sum(visits for _, visits, _ in edges) == 16
    assert game.state() == before
    assert player.select_move(ChessGame()) in ChessGame().state()["legal_moves"]


def test_invalid_evaluator():
    with pytest.raises(RuntimeError, match="invalid evaluator output"):
        MctsPlayer(lambda state, actions: (0.0, [])).search(ChessGame())
    with pytest.raises(ValueError):
        MctsPlayer(uniform, simulations=0)
