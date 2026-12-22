import math
from unittest.mock import Mock

import numpy as np
import pytest
from inference.worker import InferenceWorker
import torch
from torch.nn import functional as F

import config as cfg
from model.weights import model_payload
from inference.buffer import InferInputBuffer, InferOutputBuffer
from inference.predictor import Predictor, _legal_probabilities
from model import (
    AttentionBlock,
    HybridPolicyValueNet,
    PolicyHead,
    ResidualBlock,
    build_model,
    hybrid_attention_indices,
)


@pytest.mark.parametrize("arch", cfg.ARCHITECTURES)
def test_network_forward_and_backward(arch):
    model = build_model(cfg.ModelConfig(arch, blocks=4, channels=16))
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


def test_hybrid_block_placement_and_bf16_autocast():
    assert hybrid_attention_indices(1) == {0}
    assert hybrid_attention_indices(2) == {1}
    assert hybrid_attention_indices(3) == {2}
    assert hybrid_attention_indices(10) == {2, 5, 8}

    model = HybridPolicyValueNet(blocks=10, channels=128)
    attn_positions = {i for i, block in enumerate(model.blocks) if isinstance(block, AttentionBlock)}
    res_positions = {i for i, block in enumerate(model.blocks) if isinstance(block, ResidualBlock)}
    assert attn_positions == {2, 5, 8}
    assert res_positions == {0, 1, 3, 4, 6, 7, 9}

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        device = torch.device("cuda")
        small = HybridPolicyValueNet(blocks=3, channels=16).to(device=device, memory_format=torch.channels_last)
        states = torch.randn(2, cfg.INPUT_CHANNELS, cfg.HEIGHT, cfg.WIDTH, device=device, dtype=torch.bfloat16)
        states = states.to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            policy, wdl = small(states)
        assert torch.isfinite(policy).all()
        assert torch.isfinite(wdl).all()
        (policy.float().mean() + wdl.float().mean()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in small.parameters())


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

    batch = InferInputBuffer(3, pin_memory=False)._batch(0, 0, 3, 3)
    batch.states.zero_()
    batch.legal_action_counts.copy_(torch.tensor([2, 0, 1]))
    batch.legal_actions.copy_(torch.tensor([90, 1, 42]))
    output = InferOutputBuffer(3, pin_memory=False)._batch(0, 0, 3, 3)
    engine = Mock()
    engine.next_infer_input_batch.side_effect = [batch, None]
    engine.acquire_output.return_value = output

    predictor = Predictor(DummyModel(), torch.device("cpu"), torch.float32)
    predictor.prepare()
    InferenceWorker(predictor).run(engine)
    engine.release_input.assert_called_once_with(0)
    engine.submit_output.assert_called_once_with(0)
    response = np.concatenate([output.values.numpy(), output.legal_probs[:3].numpy()])
    np.testing.assert_allclose(response, [0.5, 0, -0.5, 0.75, 0.25, 1], atol=1e-6)


def test_sparse_probabilities_match_masked_softmax():
    logits = torch.randn(3, cfg.ACTION_SIZE) * 100
    moves = [[42, 0, 8099], [1], [12, 7]]
    expected = torch.cat([row[ids].softmax(0) for row, ids in zip(logits, moves)])
    rows = torch.tensor([0, 0, 0, 1, 2, 2])
    actions = torch.from_numpy(np.concatenate(moves).astype(np.int32))
    actual = _legal_probabilities(logits, rows, actions)
    torch.testing.assert_close(actual, expected)


def test_state_to_features_channels_last_preserves_feature_order():
    from data.position import state_to_features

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


@pytest.mark.parametrize("arch", cfg.ARCHITECTURES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_cuda_pipeline_matches_sync_across_batches(arch):
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    model = build_model(cfg.ModelConfig(arch)).to(device=device, memory_format=torch.channels_last).eval()
    predictor = Predictor(model, device, dtype)
    predictor.prepare()

    sizes = [32, 16, 1, 8, 5]
    inputs = InferInputBuffer(max(sizes), capacity=len(sizes))
    outputs = InferOutputBuffer(max(sizes), capacity=len(sizes))
    batches = []
    expected = []
    for i, n in enumerate(sizes):
        counts = torch.randint(1, 20, (n,))
        batch = inputs._batch(i, i, n, counts.sum().item())
        batch.states.random_(0, 15)
        batch.legal_action_counts.copy_(counts)
        batch.legal_actions.random_(0, cfg.ACTION_SIZE)
        batches.append(batch)
        reference = inputs._batch(i, i, n, len(batch.legal_actions))
        reference.states = reference.states.cuda()
        reference.legal_actions = reference.legal_actions.cuda()
        reference.legal_action_counts = reference.legal_action_counts.cuda()
        expected.append(tuple(t.cpu() for t in predictor(reference)))

    engine = Mock()
    engine.next_infer_input_batch.side_effect = [*batches, None]
    results = [outputs._batch(i, i, n, len(batches[i].legal_actions)) for i, n in enumerate(sizes)]
    engine.acquire_output.side_effect = results
    seen = []
    service = InferenceWorker(predictor)
    service._count = seen.append
    service.run(engine)
    engine.stop.assert_not_called()
    assert seen == sizes
    for output, (values, probs) in zip(results, expected, strict=True):
        torch.testing.assert_close(output.values[:len(values)], values, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(output.legal_probs[:len(probs)], probs, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arch", cfg.ARCHITECTURES)
def test_architecture_round_trip(arch, tmp_path):
    from model.weights import load_model

    config = cfg.ModelConfig(arch, 2, 8)
    if arch == "hybrid":
        config = cfg.ModelConfig(arch, 2, 8, num_heads=2, ffn_ratio=3)
    model = build_model(config).eval()
    path = tmp_path / "model.pt"
    torch.save(model_payload(model), path)
    restored = load_model(path).eval()
    assert restored.config == config
    if arch == "base":
        assert all(isinstance(block, ResidualBlock) for block in model.residual_blocks)
        assert not any(isinstance(m, (PolicyHead, AttentionBlock)) for m in model.modules())
        assert [type(layer) for layer in model.policy_head] == [
            torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.ReLU, torch.nn.Flatten, torch.nn.Linear,
        ]
        assert model.policy_head[-1].in_features == 2 * cfg.SQUARES
    states = torch.randn(2, cfg.INPUT_CHANNELS, cfg.HEIGHT, cfg.WIDTH)
    with torch.no_grad():
        torch.testing.assert_close(restored(states), model(states))
