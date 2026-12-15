import struct
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

import train_sample
from position import POSITION
from train_sample import ReplayBuffer, iter_samples, receive_samples, train_data_loader


def test_variable_length_samples_share_frame_memory():
    position = bytes(111) + struct.pack("<HHH", 2, 9, 18)
    first = position + struct.pack("<Hff", 9, 1.0, -1.0)
    second = position + struct.pack("<HfHff", 9, 0.25, 18, 0.75, -1.0)
    frame = struct.pack("<H", 129) + first + struct.pack("<H", 135) + second
    samples = list(iter_samples(frame))
    assert samples == [first, second]
    assert all(sample.obj is frame for sample in samples)


def test_replay_warmup_eviction_and_reuse():
    replay = ReplayBuffer(capacity=3, min_size=3, reuse_ratio=2.0)
    replay.add_batch(map(memoryview, [b"a", b"b"]))

    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            pending = worker.submit(replay.sample, 2)
            assert not pending.done()
            replay.add_batch([memoryview(b"c")])
            assert len(pending.result(timeout=1)) == 2
            assert set(replay.sample(3)) == {b"a", b"b", b"c"}
            assert replay.sample(1) is not None

            pending = worker.submit(replay.sample, 3)
            assert not pending.done()
            replay.add_batch(map(memoryview, [b"d", b"e"]))
            assert len(replay) == 3
            assert set(pending.result(timeout=1)) == {b"c", b"d", b"e"}
        finally:
            replay.close()

    assert replay.sample(1) is not None
    assert replay.sample(1) is None


def test_receiver_eof_wakes_waiting_sampler():
    replay = ReplayBuffer()
    waiting = Event()
    original_wait = replay._condition.wait

    def wait():
        waiting.set()
        return original_wait(timeout=2)

    with patch.object(replay._condition, "wait", wait), ThreadPoolExecutor(1) as worker:
        try:
            pending = worker.submit(replay.sample)
            assert waiting.wait(timeout=1)
            client = Mock()
            client.read_frame.return_value = None
            with pytest.raises(ConnectionError):
                receive_samples(client, replay)
            assert replay.should_stop
            assert pending.result(timeout=1) is None
        finally:
            replay.close()


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("value, expected_class", [(1, 0), (0, 1), (-1, 2)])
def test_train_data_loader(monkeypatch, value, expected_class, mirror):
    monkeypatch.setattr(train_sample.cfg, "MIRROR_PROBABILITY", float(mirror))
    board = bytes([1]) + bytes(89)
    position = POSITION.pack(board, 1, 20, 1, 90, 8, *([0] * 10), 3)
    actions = struct.pack("<HHH", 18, 9, 27)
    policy = struct.pack("<HfHf", 18, 0.25, 9, 0.75)
    sample = position + actions + policy + struct.pack("<f", value)
    frame = struct.pack("<H", len(sample) + 2) + sample
    monkeypatch.setattr(train_sample.cfg, "TRAIN_BATCH_SIZE", 1)
    monkeypatch.setattr(train_sample, "ReplayBuffer", lambda: ReplayBuffer(min_size=1))
    with patch("train_sample.UnixSocketClient") as client:
        connection = client.return_value.__enter__.return_value
        stopped = Event()
        connection.stop_reading.side_effect = stopped.set
        frames = iter([frame])
        def read_frame():
            data = next(frames, None)
            if data is None:
                stopped.wait(timeout=3)
            return data
        connection.read_frame.side_effect = read_frame
        loader = train_data_loader("test.sock")
        states, mask, policies, target_wdl = next(loader)
        assert states.shape == (1, 9, 10, 9)
        column = 8 if mirror else 0
        expected_actions = [8 * 90 + end for end in (17, 26, 35)] if mirror else [9, 18, 27]
        assert states[0, :, 0, column].tolist() == [1, 8, 0, 0, 0, 0, 0, -1, 20]
        assert np.flatnonzero(mask[0]).tolist() == expected_actions
        assert policies[0, expected_actions].tolist() == [0.75, 0.25, 0.0]
        assert target_wdl.dtype == np.int64
        assert target_wdl.tolist() == [expected_class]
        policies.fill(1)
        assert next(loader)[2].sum() == 1
        loader.close()


@pytest.mark.parametrize("frame_size", [2, 4])
def test_sample_limit_stops_without_spending_remaining_budget(frame_size):
    replay = ReplayBuffer(capacity=3, min_size=2, max_samples=3)
    replay.add_batch([memoryview(b"a")])
    client = Mock()
    client.read_frame.side_effect = [struct.pack("<Hc", 3, b"b") * frame_size]

    with ThreadPoolExecutor(1) as worker:
        pending = worker.submit(replay.sample, 2)
        receive_samples(client, replay)
        assert pending.result(timeout=1) is None

    client.read_frame.assert_called_once()
    assert replay.received_samples == 3
    assert replay.sampled_samples == 0
    assert replay.sample(2) is None


def test_session_games_count_first_positions_across_batches():
    replay = ReplayBuffer(capacity=4)
    def position(moves):
        return memoryview(POSITION.pack(bytes(90), 0, 0, moves, *([0] * 12), 0))

    replay.add_batch([position(0), position(1)])
    replay.add_batch([position(2), position(0)])
    assert replay.session_games == 2


def test_full_buffer_waits_for_reuse_and_allows_partial_batch():
    replay = ReplayBuffer(capacity=3, min_size=3, reuse_ratio=1)
    replay.add_batch(map(memoryview, [b"a", b"b", b"c"]))
    with ThreadPoolExecutor(1) as worker:
        try:
            pending = worker.submit(replay.add_batch, [memoryview(b"d")])
            assert not pending.done()
            assert len(replay.sample(2)) == 2
            pending.result(timeout=2)
            assert set(replay.samples) == {b"b", b"c", b"d"}
            assert len(replay.sample(2)) == 2
        finally:
            replay.stop()


def test_stop_wakes_blocked_producer():
    replay = ReplayBuffer(capacity=2, min_size=1)
    replay.add_batch(map(memoryview, [b"a", b"b"]))
    with ThreadPoolExecutor(1) as worker:
        pending = worker.submit(replay.add_batch, [memoryview(b"c")])
        replay.stop()
        pending.result(timeout=2)
        assert replay.received_samples == 2


def test_checkpoint_restores_wrapped_buffer_and_sampling_budget():
    replay = ReplayBuffer(capacity=3, min_size=2, reuse_ratio=2)
    replay.add_batch(map(memoryview, [b"a", b"bb", b"ccc"]))
    replay.sample(3)
    replay.sample(3)
    replay.add_batch([memoryview(b"dddd")])
    replay.stop()
    snapshot = replay.state_dict()
    restored = ReplayBuffer(capacity=3, min_size=2, reuse_ratio=2)
    restored.load_state_dict(snapshot)
    assert restored.samples == [b"dddd", b"bb", b"ccc"]
    assert (restored.received_samples, restored.sampled_samples) == (4, 6)
    assert len(restored.sample(2)) == 2
    restored.add_batch([memoryview(b"e")])
    assert restored.samples == [b"dddd", b"e", b"ccc"]
    restored.close()
    assert restored.sample(2) is not None
    assert restored.sample(2) is None
    smaller = ReplayBuffer(capacity=2)
    smaller.load_state_dict(snapshot)
    assert smaller.samples == [b"ccc", b"dddd"]
