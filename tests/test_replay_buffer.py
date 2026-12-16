import struct
import numpy as np
import pytest

from chess_engine import TrainData
from sample_data import row
from split_supervised import write_frame


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("value, expected_class", [(1, 0), (0, 1), (-1, 2)])
def test_train_batch(tmp_path, value, expected_class, mirror):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(value, 1)])
    replay = TrainData(1, 1, 1, 2, float(mirror), 1, path)
    states, mask, policies, wdl = replay.next_train_batch()
    column = 8 if mirror else 0
    actions = [8 * 90 + end for end in (17, 26, 35)] if mirror else [9, 18, 27]
    assert states.shape == (1, 9, 10, 9)
    assert states[0, :, 0, column].tolist() == [1, 8, 0, 0, 0, 0, 0, 1, 20]
    assert np.flatnonzero(mask[0]).tolist() == actions
    assert policies[0, actions].tolist() == [0.75, 0.25, 0.0]
    assert wdl.dtype == np.int64 and wdl.tolist() == [expected_class]
    policies.fill(1)
    assert replay.next_train_batch()[2].sum() == 1
    assert replay.finished and replay.next_train_batch() is None


def test_resume_inside_frame_and_evict(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1), row(0, 1), row(-1)])
        write_frame(out, [row(1, 1), row(0)])
    replay = TrainData(2, 2, 2, 2, 0, 4, path)
    assert sorted(replay.next_train_batch()[3]) == [0, 1]
    assert replay.session_games == 1
    restored = TrainData(2, 2, 2, 2, 0, 4, path)
    restored.restore(replay.snapshot())
    assert sorted(restored.next_train_batch()[3]) == [0, 1]
    assert sorted(restored.next_train_batch()[3]) == [1, 2]
    assert sorted(restored.next_train_batch()[3]) == [0, 2]
    assert (len(restored), restored.received_samples, restored.sampled_samples) == (2, 4, 8)
    assert restored.finished and restored.session_games == 1
    smaller = TrainData(1, 1, 1, 3, 0, 4, path)
    smaller.restore(restored.snapshot())
    assert smaller.next_train_batch()[3].item() == 0


def test_short_supervised_source_retains_warmup(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1)])
    replay = TrainData(3, 2, 2, 1, 0, 3, path, mix=(1., .25, 2))
    assert replay.next_train_batch() is None
    assert len(replay) == 1 and not replay.finished


@pytest.mark.parametrize("data", [b"x", struct.pack("<I", 10) + b"x", struct.pack("<IH", 2, 0)])
def test_corrupt_frame(tmp_path, data):
    path = tmp_path / "data"
    path.write_bytes(data)
    with pytest.raises(RuntimeError):
        TrainData(1, 1, 1, 1, 0, 1, path).next_train_batch()


def test_fixed_mix_fallback_and_resume(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1)] * 8)
    replay = TrainData(4, 4, 4, 2, 0, 32, path, mix=(.25, .25, 2))
    assert replay.needs_selfplay and replay.supervised_ratio == .25
    for _ in range(4):
        assert replay.next_train_batch()[3].tolist() == [0] * 4
    assert replay.next_train_batch() is None
    assert replay.supervised_sampled == replay.sampled_samples == 16
    restored = TrainData(4, 4, 4, 2, 0, 32, path, mix=(.25, .25, 2))
    restored.restore(replay.snapshot())
    assert restored.received_samples == 8 and not restored.finished
    assert restored.next_train_batch() is None
    assert restored.supervised_sampled == 16


def test_single_source_endpoints(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1)])
    pure = TrainData(1, 1, 1, 1, 0, 10, path, mix=(1, 1, 2))
    assert not pure.needs_selfplay
    assert pure.next_train_batch() is not None
    assert pure.next_train_batch() is None and pure.finished
    live = TrainData(1, 1, 1, 1, 0, 10, path, mix=(0, 0, 2))
    assert live.needs_selfplay and live.next_train_batch() is None
    assert live.received_samples == 0 and live.supervised_ratio == 0


def test_reset_replay_keeps_file_cursor_and_counters(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1), row(-1)])
    data = TrainData(1, 1, 1, 1, 0, 4, path)
    assert data.next_train_batch()[3].item() == 0
    fresh = TrainData(1, 1, 1, 1, 0, 4, path)
    fresh.restore(data.snapshot(), reset_replay=True)
    assert (len(fresh), fresh.received_samples, fresh.sampled_samples) == (0, 1, 1)
    assert fresh.next_train_batch()[3].item() == 2


def test_reset_after_first_pass_refills_without_double_counting(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1), row(-1)])
    data = TrainData(2, 2, 2, 1, 0, 8, path, mix=(1., .25, 2))
    assert data.next_train_batch() is not None
    assert data.next_train_batch() is None
    fresh = TrainData(2, 2, 2, 1, 0, 8, path, mix=(1., .25, 2))
    fresh.restore(data.snapshot(), reset_replay=True)
    assert len(fresh) == 0
    assert fresh.next_train_batch() is None
    assert (len(fresh), fresh.received_samples, fresh.sampled_samples) == (2, 2, 2)


def test_legacy_red_side_decodes_and_respects_exclusions(tmp_path):
    path = tmp_path / "data"
    legacy = bytearray(row(1))
    legacy[90] = 0
    with path.open("wb") as out:
        write_frame(out, [legacy, row(-1)])
    data = TrainData(1, 1, 1, 1, 0, 1, path)
    assert data.next_train_batch()[3].item() == 0
    filtered = TrainData(1, 1, 1, 1, 0, 1, path)
    filtered.exclude_positions([bytes(legacy[:90]) + b"\xff"])
    assert filtered.next_train_batch()[3].item() == 2
