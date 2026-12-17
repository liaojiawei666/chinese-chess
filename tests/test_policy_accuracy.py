from pathlib import Path
import pytest


@pytest.fixture
def policy_acc(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import policy_accuracy
    return policy_accuracy


def test_move_coordinates_and_top_n(policy_acc):
    assert policy_acc.action_id("a9i0") == 89
    assert policy_acc.action_id("i0a9") == 89 * 90
    assert policy_acc.summarize([1, 3, 5, 6]) == {
        "positions": 4,
        "top1": 0.25,
        "top3": 0.5,
        "top5": 0.75,
    }
