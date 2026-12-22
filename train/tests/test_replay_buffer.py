from data.replay import ReplayBuffer


def test_fifo_and_random_sampling():
    pool = ReplayBuffer(3)
    pool.push([b"a", b"b"])
    assert pool.ordered() == [b"a", b"b"]
    pool.push([b"c", b"d", b"e"])
    assert pool.ordered() == [b"c", b"d", b"e"]
    assert sorted(pool.sample(3)) == pool.ordered()
    assert len(pool) == 3
