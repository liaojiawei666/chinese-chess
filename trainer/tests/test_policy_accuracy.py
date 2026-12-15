from policy_accuracy import action_id, summarize


def test_move_coordinates_and_top_n():
    assert action_id("a9i0") == 89
    assert action_id("i0a9") == 89 * 90
    assert summarize([1, 3, 5, 6]) == {
        "positions": 4, "top1": 0.25, "top3": 0.5, "top5": 0.75,
    }
