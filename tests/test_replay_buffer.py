import struct
import numpy as np
import pytest

from sample_data import row, write_frame
from train_data import MixConfig, ReplayConfig, TrainData


def _make_data(capacity, min_size, batch, reuse, mirror, limit, path=None, mix=None):
    return TrainData(
        supervised=path,
        replay=ReplayConfig(capacity, min_size, batch, reuse, float(mirror), limit),
        mix=None if mix is None else MixConfig(*mix),
    )


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("value, expected_class", [(1, 0), (0, 1), (-1, 2)])
def test_train_batch(tmp_path, value, expected_class, mirror):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(value, 1)])
    replay = _make_data(1, 1, 1, 2, mirror, 1, path)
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


def test_resume_between_frames_and_evict(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1), row(0, 1)])
        write_frame(out, [row(-1)])
        write_frame(out, [row(1, 1)])
        write_frame(out, [row(0)])
    replay = _make_data(2, 2, 2, 2, 0, 4, path)
    assert sorted(replay.next_train_batch()[3]) == [0, 1]
    assert replay.stats().session_games == 0
    restored = _make_data(2, 2, 2, 2, 0, 4, path)
    restored.restore(replay.snapshot())
    assert sorted(restored.next_train_batch()[3]) == [0, 1]
    assert sorted(restored.next_train_batch()[3]) == [1, 2]
    assert sorted(restored.next_train_batch()[3]) == [0, 2]
    stats = restored.stats()
    assert (len(restored), stats.received_samples, stats.sampled_samples) == (2, 4, 8)
    assert restored.finished and stats.session_games == 0
    smaller = _make_data(1, 1, 1, 3, 0, 4, path)
    smaller.restore(restored.snapshot())
    assert smaller.next_train_batch()[3].item() == 0


def test_short_supervised_source_retains_warmup(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1)])
    replay = _make_data(3, 2, 2, 1, 0, 3, path, mix=(1.0, 0.25, 2))
    assert replay.next_train_batch() is None
    assert len(replay) == 1 and not replay.finished


@pytest.mark.parametrize("data", [b"x", struct.pack("<I", 10) + b"x", struct.pack("<IH", 2, 0)])
def test_corrupt_frame(tmp_path, data):
    path = tmp_path / "data"
    path.write_bytes(data)
    with pytest.raises((ValueError, RuntimeError)):
        _make_data(1, 1, 1, 1, 0, 1, path).next_train_batch()


def test_fixed_mix_fallback_and_resume(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1)] * 8)
    replay = _make_data(4, 4, 4, 2, 0, 32, path, mix=(0.25, 0.25, 2))
    assert replay.needs_selfplay and replay.stats().supervised_ratio == 0.25
    for _ in range(4):
        assert replay.next_train_batch()[3].tolist() == [0] * 4
    assert replay.next_train_batch() is None
    assert replay.stats().supervised_sampled == replay.stats().sampled_samples == 16
    restored = _make_data(4, 4, 4, 2, 0, 32, path, mix=(0.25, 0.25, 2))
    restored.restore(replay.snapshot())
    assert restored.received_samples == 8 and not restored.finished
    assert restored.next_train_batch() is None
    assert restored.stats().supervised_sampled == 16


def test_single_source_endpoints(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1)])
    pure = _make_data(1, 1, 1, 1, 0, 10, path, mix=(1, 1, 2))
    assert not pure.needs_selfplay
    assert pure.next_train_batch() is not None
    assert pure.next_train_batch() is None and pure.finished
    live = _make_data(1, 1, 1, 1, 0, 10, path, mix=(0, 0, 2))
    assert live.needs_selfplay and live.next_train_batch() is None
    assert live.received_samples == 0 and live.stats().supervised_ratio == 0


def test_schedule_uses_only_live_progress_and_respects_credit(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1)] * 256)
    data = _make_data(256, 256, 256, 2.0, 0.0, 4096, path, mix=(0.75, 0.25, 512))
    data._read_supervised_frame()
    assert data.stats().supervised_ratio == 0.75
    assert data._sample_counts() == (0, 256)

    frame = path.read_bytes()[4:]
    data._live.push_frame(frame)
    assert data._sample_counts() == (128, 128)

    data._live.sample(250, 0.0)
    data._live.sample(250, 0.0)
    assert data._sample_counts() == (12, 244)

    for _ in range(3):
        data._live.push_frame(frame)
    assert data.stats().supervised_ratio == 0.25
    assert data._sample_counts() == (192, 64)


def test_zero_stable_ratio_transitions_to_pure_selfplay(tmp_path):
    path = tmp_path / "data"
    with path.open("wb") as out:
        write_frame(out, [row(1)] * 256)
    data = _make_data(256, 256, 256, 2.0, 0.0, 4096, path, mix=(1.0, 0.0, 512))
    data._read_supervised_frame()
    frame = path.read_bytes()[4:]
    data._live.push_frame(frame)
    assert data.stats().supervised_ratio == 0.5
    assert data._sample_counts() == (128, 128)

    data._live.push_frame(frame)
    assert data.stats().supervised_ratio == 0.0
    assert data._ready()
    assert data._sample_counts() == (256, 0)

    # 耗尽自对弈复用额度后不再回退到监督样本。
    saved = bytearray(data._live.save())
    struct.pack_into("<Q", saved, 12, data._live.received * 2)
    data._live.restore(bytes(saved))
    assert not data._ready()
    assert data.next_train_batch() is None
