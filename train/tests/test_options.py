import pytest

import config as cfg


def test_run_options(tmp_path):
    defaults = cfg.parse_args(["reinforcement"])
    player = defaults.selfplay().player
    assert (player.num_simulations, player.fast_simulations, player.full_search_prob) == (600, 160, 0.25)
    assert (player.temperature, player.min_temperature, player.temperature_decay_moves) == (1.0, 0.0, 30)
    assert (player.dirichlet_fraction, player.min_dirichlet_fraction, player.dirichlet_decay_moves) == (0.25, 0.0, 50)
    assert defaults.train_batch_size == 512
    assert defaults.max_samples == 12_500_000
    assert (defaults.channels, defaults.blocks) == (192, 15)
    assert defaults.arch == "resnet"
    assert defaults.parallel_games == 4096
    inference = defaults.selfplay().inference
    assert (inference.max_batch_size, inference.input_slots, inference.output_slots, inference.timeout_ms) == (1024, 4, 4, 3)
    assert defaults.selfplay().num_parallel_games == 4096
    assert cfg.parse_args(["reinforcement", "--infer-batch-size", "512"]).parallel_games == 2048

    options = cfg.parse_args(
        "reinforcement --run-name tiny --arch hybrid --blocks 2 --channels 16 --simulations 4 --fast-simulations 2 "
        "--max-samples 20000 --parallel-games 64 --train-batch-size 8 --infer-batch-size 16".split()
    )
    options.runs_dir = tmp_path
    assert options.model_dir == tmp_path / "tiny"
    assert options.log_dir == tmp_path / "tiny/logs"
    assert (options.arch, options.blocks, options.channels) == ("hybrid", 2, 16)
    assert (options.train_batch_size, options.max_samples) == (8, 20000)
    selfplay = options.selfplay()
    assert selfplay.player.num_simulations == 4
    assert selfplay.num_parallel_games == 64
    assert selfplay.inference.max_batch_size == 16


def test_run_name_stays_in_runs_directory():
    with pytest.raises(SystemExit):
        cfg.parse_args(["reinforcement", "--run-name", "../other"])


def test_modes(tmp_path):
    path = tmp_path / "train.bin"
    path.touch()
    assert cfg.parse_args(["reinforcement"]).run_name == "reinforcement"
    args = ["supervised", "--data", str(path), "--epochs", "2"]
    assert cfg.parse_args(args).run_name == "supervised"
    assert cfg.parse_args(args + ["--arch", "hybrid"]).run_name == "supervised-hybrid"
    for options in ([], args + ["--reuse-ratio", "2"], ["reinforcement", "--epochs", "1"]):
        with pytest.raises(SystemExit):
            cfg.parse_args(options)


def test_init_weights_option(tmp_path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"pt")
    assert cfg.parse_args(["reinforcement", "--init-weights", str(weights)]).init_weights == weights
    with pytest.raises(SystemExit):
        cfg.parse_args(["reinforcement", "--init-weights", str(tmp_path / "missing.pt")])


def test_arch_option_validation():
    assert cfg.parse_args(["reinforcement", "--arch", "hybrid"]).arch == "hybrid"
    with pytest.raises(SystemExit):
        cfg.parse_args(["reinforcement", "--arch", "unknown"])
    with pytest.raises(SystemExit):
        cfg.parse_args(["reinforcement", "--arch", "hybrid", "--channels", "10"])
    with pytest.raises(SystemExit):
        cfg.parse_args(["reinforcement", "--parallel-games", "0"])
