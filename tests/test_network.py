import math
from unittest.mock import Mock

import numpy as np
import torch
from torch.nn import functional as F

import config as cfg
from inference import Predictor, _action_rows, _legal_probabilities, serve
from network import PolicyHead, PolicyValueNet


def test_network_forward_and_backward():
    model = PolicyValueNet()
    states = torch.randn(3, cfg.INPUT_CHANNELS, cfg.HEIGHT, cfg.WIDTH)
    policy, wdl = model(states)
    assert policy.shape == (3, cfg.ACTION_SIZE)
    assert wdl.shape == (3, 3)

    policy_loss = F.cross_entropy(policy, torch.tensor([1, 90, 42]))
    wdl_loss = F.cross_entropy(wdl, torch.tensor([0, 1, 2]))
    (policy_loss + wdl_loss).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_policy_action_order():
    head = PolicyHead()
    features = torch.randn(1, cfg.HIDDEN_CHANNELS, cfg.HEIGHT, cfg.WIDTH)
    origin = head.origin(features)[0, :, 1, 2]
    destination = head.destination(features)[0, :, 4, 5]
    action = (1 * cfg.WIDTH + 2) * cfg.SQUARES + (4 * cfg.WIDTH + 5)
    expected = torch.dot(origin, destination) / math.sqrt(cfg.POLICY_CHANNELS)
    torch.testing.assert_close(head(features)[0, action], expected)


def test_inference_frame_preserves_action_order_and_empty_rows():
    class DummyModel(torch.nn.Module):
        def forward(self, features):
            assert len(features) == 3
            logits = torch.zeros(3, cfg.ACTION_SIZE)
            logits[0, 90] = math.log(3)
            logits[0, 0] = 1000  # 非法动作不参与归一化
            return logits, torch.log(torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]]))

    batch = Mock(
        states=np.zeros((3, 9, 10, 9), np.int8),
        action_offsets=np.array([0, 2, 2, 3], np.uint32),
        action_ids=np.array([90, 1, 42], np.uint16),
    )
    engine = Mock()
    engine.next_inference_batch.side_effect = [batch, None]

    predictor = Predictor(DummyModel(), torch.device("cpu"), torch.float32)
    predictor.prepare()
    serve(engine, predictor)
    response = np.concatenate(batch.complete.call_args.args)
    np.testing.assert_allclose(response, [0.5, 0, -0.5, 0.75, 0.25, 1], atol=1e-6)


def test_sparse_probabilities_match_masked_softmax():
    logits = torch.randn(3, cfg.ACTION_SIZE) * 100
    moves = [[42, 0, 8099], [1], [12, 7]]
    expected = torch.cat([row[ids].softmax(0) for row, ids in zip(logits, moves)])
    offsets = np.array([0, 3, 4, 6], "<u4")
    rows = torch.from_numpy(_action_rows(len(logits), offsets)).to(dtype=torch.long)
    actions = torch.from_numpy(np.concatenate(moves).astype(np.int32))
    actual = _legal_probabilities(logits, rows, actions)
    torch.testing.assert_close(actual, expected)


def test_state_to_features_channels_last_preserves_feature_order():
    from position import state_to_features

    states = np.random.default_rng(42).integers(
        0, 15, (3, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH), dtype=np.int8
    )
    states[:, -2] = np.array([1, -1, 1])[:, None, None]
    states[:, -1] = np.array([0, 73, 120])[:, None, None]
    raw = torch.from_numpy(states)
    for dtype in (torch.float32, torch.bfloat16):
        features = state_to_features(states, torch.device("cpu"), dtype)
        assert features.is_contiguous(memory_format=torch.channels_last)
        assert features.dtype == dtype
        planes = raw[:, : cfg.HISTORY, None] == torch.arange(1, 15).view(1, 1, 14, 1, 1)
        expected = torch.cat([
            planes.flatten(1, 2), raw[:, -2:-1], raw[:, -1:].to(dtype) / cfg.NO_CAPTURE_DRAW_MOVES,
        ], dim=1)
        assert torch.equal(features, expected)


def test_serve_cuda_double_buffer_matches_sync_across_batches():
    if not torch.cuda.is_available():
        return

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    model = PolicyValueNet().to(device=device, memory_format=torch.channels_last).eval()
    predictor = Predictor(model, device, dtype)
    predictor.prepare()

    rng = np.random.default_rng(7)
    batches = []
    expected = []
    recorded = []
    for batch_size in (32, 16, 1, 8, 5):
        states = rng.integers(0, 15, (batch_size, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH), dtype=np.int8)
        counts = rng.integers(1, 20, size=batch_size, dtype=np.int32)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)
        action_ids = rng.integers(0, cfg.ACTION_SIZE, size=int(offsets[-1]), dtype=np.uint16)
        exp_val, exp_prob = predictor(states, offsets, action_ids)
        expected.append((exp_val.copy(), exp_prob.copy()))
        batch = Mock(states=states, action_offsets=offsets, action_ids=action_ids)
        batch.complete.side_effect = lambda v, p: recorded.append((v.copy(), p.copy()))
        batches.append(batch)

    engine = Mock()
    engine.next_inference_batch.side_effect = [*batches, None]
    seen = []
    serve(engine, predictor, on_batch=seen.append)

    assert seen == [32, 16, 1, 8, 5]
    for (got_val, got_prob), (exp_val, exp_prob) in zip(recorded, expected, strict=True):
        np.testing.assert_allclose(got_val, exp_val, atol=1e-5)
        np.testing.assert_allclose(got_prob, exp_prob, atol=1e-5)
