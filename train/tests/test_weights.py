from pathlib import Path

import pytest
import torch

from config import ModelConfig
from model import build_model
from model.weights import load_model, model_payload, restore_weights


@pytest.mark.parametrize("arch", ["base", "resnet", "hybrid"])
def test_migrate_weights(arch, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from migrate_weights import migrate

    model = build_model(ModelConfig(arch, 2, 8))
    state = model.state_dict()
    path = tmp_path / "weights.pt"
    raw = {"model": state, "global_step": 42} if arch == "hybrid" else state
    torch.save(raw, path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="migrate_weights"):
        load_model(path)
    assert migrate(path, apply=False) == arch
    assert path.read_bytes() == original
    assert migrate(path, apply=True) == arch
    restored = load_model(path)
    assert restored.config == model.config
    torch.testing.assert_close(restored.state_dict(), state)
    if arch == "hybrid":
        assert torch.load(path, weights_only=True)["global_step"] == 42
    migrate(path, apply=True)
    assert path.with_suffix(".pt.bak").read_bytes() == original


def test_restore_rejects_mismatched_config():
    model = build_model(ModelConfig("resnet", 2, 8))
    data = model_payload(model)
    data["config"]["blocks"] = 3
    with pytest.raises(ValueError, match="不一致"):
        restore_weights(model, data)
