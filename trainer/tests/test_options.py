import config as cfg
import pytest


def test_run_options(tmp_path, monkeypatch):
    defaults = cfg.parse_args([])
    player = defaults.selfplay().player
    assert player.num_simulations == 256
    assert (player.temperature, player.min_temperature, player.temperature_decay_moves) == (1.0, 0.1, 80)
    assert (player.dirichlet_fraction, player.min_dirichlet_fraction, player.dirichlet_decay_moves) == (0.25, 0.05, 120)
    assert cfg.EvaluationConfig([]).player.num_simulations == 512
    options = cfg.parse_args(
        "--run-name tiny --blocks 2 --channels 16 --simulations 4 --eval-simulations 32 "
        "--max-samples 20000 --parallel-games 64 --train-batch-size 8 --infer-batch-size 16".split()
    )
    monkeypatch.setattr(cfg, "RUNS_DIR", tmp_path)
    for name in ("MODEL_DIR", "LOG_DIR", "RESIDUAL_BLOCKS", "HIDDEN_CHANNELS",
                 "TRAIN_BATCH_SIZE", "MAX_SAMPLES", "EVALUATION_SIMULATIONS"):
        monkeypatch.setattr(cfg, name, getattr(cfg, name))
    options.apply()
    assert cfg.MODEL_DIR == tmp_path / "tiny"
    assert cfg.LOG_DIR == cfg.MODEL_DIR / "logs"
    assert (cfg.RESIDUAL_BLOCKS, cfg.HIDDEN_CHANNELS) == (2, 16)
    assert (cfg.TRAIN_BATCH_SIZE, cfg.MAX_SAMPLES) == (8, 20000)
    assert cfg.EvaluationConfig([]).player.num_simulations == 32
    selfplay = options.selfplay()
    assert selfplay.player.num_simulations == 4
    assert selfplay.num_parallel_games == 64
    assert selfplay.inference.batch_size == 16


def test_run_name_stays_in_runs_directory():
    with pytest.raises(SystemExit):
        cfg.parse_args(["--run-name", "../other"])


def test_supervised_run_uses_separate_checkpoint():
    assert cfg.parse_args([]).run_name == "default"
    assert cfg.parse_args(["--supervised", "train.bin"]).run_name == "supervised"
    assert cfg.parse_args(["--supervised", "train.bin", "--run-name", "custom"]).run_name == "custom"
