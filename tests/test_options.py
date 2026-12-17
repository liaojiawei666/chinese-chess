import pytest

import config as cfg


def test_run_options(tmp_path):
    defaults = cfg.parse_args([])
    player = defaults.selfplay().player
    assert (player.num_simulations, player.fast_simulations, player.full_search_prob) == (600, 160, 0.25)
    assert (player.temperature, player.min_temperature, player.temperature_decay_moves) == (1.0, 0.0, 30)
    assert (player.dirichlet_fraction, player.min_dirichlet_fraction, player.dirichlet_decay_moves) == (0.25, 0.0, 50)
    assert defaults.snapshot_interval == cfg.SNAPSHOT_INTERVAL
    assert defaults.max_samples == 25_000_000

    options = cfg.parse_args(
        "--run-name tiny --blocks 2 --channels 16 --simulations 4 --fast-simulations 2 "
        "--max-samples 20000 --parallel-games 64 --train-batch-size 8 --infer-batch-size 16 "
        "--snapshot-interval 500".split()
    )
    options.runs_dir = tmp_path
    assert options.model_dir == tmp_path / "tiny"
    assert options.log_dir == tmp_path / "tiny/logs"
    assert (options.blocks, options.channels) == (2, 16)
    assert (options.train_batch_size, options.max_samples, options.snapshot_interval) == (8, 20000, 500)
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


def test_mix_options():
    defaults = cfg.parse_args(["--supervised", "train.bin"])
    assert (defaults.initial_supervised_ratio, defaults.stable_supervised_ratio) == (1, 0.25)
    custom = cfg.parse_args(
        "--supervised train.bin --initial-supervised-ratio .75 "
        "--stable-supervised-ratio .125 --mix-transition-samples 100".split()
    )
    assert (custom.initial_supervised_ratio, custom.stable_supervised_ratio) == (0.75, 0.125)
    assert custom.mix_transition_samples == 100
    assert cfg.parse_args([]).initial_supervised_ratio == 0
    for flags in (
        "--initial-supervised-ratio -0.1",
        "--stable-supervised-ratio 1.01",
        "--initial-supervised-ratio nan",
        "--mix-transition-samples 0",
        "--snapshot-interval 0",
    ):
        with pytest.raises(SystemExit):
            cfg.parse_args(["--supervised", "train.bin", *flags.split()])
    with pytest.raises(SystemExit):
        cfg.parse_args(["--stable-supervised-ratio", ".25"])
