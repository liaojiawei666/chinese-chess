
import pytest
import torch

from data.batch import TrainingBatch
from data.reinforcement import ReinforcementLoader
from data.supervised import SupervisedLoader
from sample_data import row, write_frame


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("value, expected", [(1, 0), (0, 1), (-1, 2)])
def test_train_batch(value, expected, mirror):
    states, mask, policy, wdl = TrainingBatch.from_samples([row(value, 1)], float(mirror))
    column = 8 if mirror else 0
    actions = [8 * 90 + end for end in (17, 26, 35)] if mirror else [9, 18, 27]
    assert states.shape == (1, 9, 10, 9)
    assert states[0, :, 0, column].tolist() == [1, 8, 0, 0, 0, 0, 0, 1, 20]
    assert mask[0].nonzero().flatten().tolist() == actions
    assert policy[0, actions].tolist() == [0.75, 0.25, 0.0]
    assert wdl.dtype == torch.int64 and wdl.tolist() == [expected]


def test_epochs_and_resume_inside_shuffled_block(tmp_path):
    path = tmp_path / "samples"
    with path.open("wb") as out:
        write_frame(out, [row(1), row(0), row(-1)])
        write_frame(out, [row(1), row(1)])
    loader = SupervisedLoader(path, 2, epochs=2, block_size=3)
    first = loader.next_train_batch().values.tolist()
    restored = SupervisedLoader(path, 2, epochs=2, block_size=3)
    restored.load_state_dict(loader.state_dict())
    remaining = [batch.values.tolist() for batch in restored]
    assert list(map(len, remaining)) == [2, 1, 2, 2, 1]
    assert sorted(first + sum(remaining[:2], [])) == sorted(sum(remaining[2:], [])) == [0, 0, 0, 1, 2]
    assert restored.progress == 1 and restored.sampled_samples == 10


def test_replay_credit_resume_and_tail():
    pulls = []
    def pull(limit):
        pulls.append(limit)
        return [row(1)] * limit
    loader = ReinforcementLoader(pull, 2, 5, min_size=2, capacity=3, pull_size=2, reuse_ratio=1.5)
    assert len(loader.next_train_batch().values) == 2
    restored = ReinforcementLoader(pull, 2, 5, min_size=2, capacity=3, pull_size=2, reuse_ratio=1.5)
    restored.load_state_dict(loader.state_dict())
    assert [len(batch.values) for batch in restored] == [2, 2, 1]
    assert pulls == [2, 2, 1]
    assert restored.sampled_samples == 7 and restored.progress == 1


def test_replay_wait_and_stop():
    rows = iter([[row(0)] * 2, None])
    loader = ReinforcementLoader(lambda n: next(rows), 2, 4, min_size=2, reuse_ratio=1)
    assert loader.next_train_batch() is not None
    assert loader.next_train_batch(timeout=0) is None
    loader.stopping.set()
    assert loader.next_train_batch() is None
    assert not loader.finished
