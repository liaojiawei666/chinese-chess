"""Sweep concurrent self-play games with NumPy predictions and simulated training."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
from threading import Lock
from time import perf_counter, process_time, sleep

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from selfplay import SelfplayEngine
from data.reinforcement import ReinforcementLoader


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--parallel-games", nargs="+", type=positive,
                        default=[32, 64, 128, 256, 512, 1024, 2048])
    parser.add_argument("--simulations", type=positive, default=8)
    parser.add_argument("--infer-batch", type=positive, default=cfg.InferenceConfig.max_batch_size)
    parser.add_argument("--train-batch", type=positive, default=cfg.TRAIN_BATCH_SIZE)
    parser.add_argument("--warmup", type=positive, default=2)
    parser.add_argument("--first-batch-timeout", type=positive,
                        help="wait up to this many seconds for a training batch before warmup")
    parser.add_argument("--seconds", type=positive, default=5)
    parser.add_argument("--rounds", type=positive, default=3)
    parser.add_argument("--gpu-profile", choices=["none", "3070ti"], default="none",
                        help="simulate one shared GPU using docs/performance.md timings")
    parser.add_argument("--predict-ms", type=float, help="override prediction ms at --infer-batch")
    parser.add_argument("--train-ms", type=float, help="override ms per training step")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    for ms in (args.predict_ms, args.train_ms):
        if ms is not None and (not np.isfinite(ms) or ms < 0):
            parser.error("latencies must be finite and nonnegative")
    if args.seed < 0 or len(set(args.parallel_games)) != len(args.parallel_games):
        parser.error("use a nonnegative seed and distinct game counts")
    return args


# BF16 network timings in docs/performance.md. Continue the last slope above 1024.
def interpolate_ms(size, timings):
    sizes = (0, 128, 256, 512, 1024)
    if size > sizes[-1]:
        return timings[-1] + (size - 1024) * (timings[-1] - timings[-2]) / 512
    return float(np.interp(size, sizes, (0, *timings)))


class SimulatedGPU:
    """Reserve FIFO time slots for both Python threads without touching CUDA."""

    def __init__(self, args):
        self.lock = Lock()
        self.available = 0.
        self.args = args
        self.train_ms = args.train_ms
        if self.train_ms is None:
            self.train_ms = (interpolate_ms(args.train_batch, (10.36, 18.35, 33.84, 66.06))
                             if args.gpu_profile == "3070ti" else 0.)

    def predict_ms(self, size):
        if self.args.predict_ms is not None:
            return self.args.predict_ms * size / self.args.infer_batch
        if self.args.gpu_profile == "3070ti":
            return interpolate_ms(size, (3.04, 5.32, 9.96, 18.57))
        return 0.

    def wait(self, ms):
        if ms:
            with self.lock:
                end = max(perf_counter(), self.available) + ms / 1000
                self.available = end
            sleep(max(0., end - perf_counter()))


def random_predictor(rng, gpu):
    def predict(states, counts, actions):
        values = rng.random(len(states), dtype=np.float32) * 2 - 1
        weights = 1 - rng.random(len(actions), dtype=np.float32)
        # Empty rows have no entries in the flattened probability array.
        starts = (np.cumsum(counts) - counts)[counts > 0]
        sums = np.add.reduceat(weights, starts)
        weights /= np.repeat(sums, counts[counts > 0])
        gpu.wait(gpu.predict_ms(len(states)))
        return values, weights
    return predict


class SimulatedPredictor:
    device = torch.device("cpu")

    def __init__(self, rng, gpu):
        self.predict = random_predictor(rng, gpu)

    def prepare(self):
        pass

    def __call__(self, batch):
        states, actions, counts = batch.arrays()
        values, probs = self.predict(states, counts, actions)
        return torch.from_numpy(values), torch.from_numpy(probs)


def random_train_step(batch, rng, gpu):
    # Consume a real replay batch and simulate per-position policy and value losses.
    losses = rng.random((len(batch[0]), 2), dtype=np.float32).mean(axis=0)
    gpu.wait(gpu.train_ms)
    return losses


def consume(data, engine, seconds, rng, gpu):
    before = engine.stats()
    received, sampled = data.received_samples, data.sampled_samples
    cpu = process_time()
    start = perf_counter()
    steps = 0
    while (remaining := start + seconds - perf_counter()) > 0:
        batch = data.next_train_batch(timeout=min(.1, remaining))
        if batch is not None:
            random_train_step(batch, rng, gpu)
            steps += 1
        elif data.finished:
            raise RuntimeError("unexpected end of self-play")
    elapsed = perf_counter() - start
    cpu = process_time() - cpu
    after = engine.stats()
    positions = after.inference_positions - before.inference_positions
    batches = after.inference_batches - before.inference_batches
    return dict(elapsed_s=elapsed, moves_s=(after.moves - before.moves) / elapsed,
                positions_s=positions / elapsed, mean_batch=positions / max(1, batches),
                cpu_cores=cpu / elapsed, steps=steps,
                received_s=(data.received_samples - received) / elapsed,
                train_sps=(data.sampled_samples - sampled) / elapsed)


def measure(args, games, seed):
    config = cfg.SelfplayConfig(num_parallel_games=games)
    config.player.num_simulations = config.player.fast_simulations = args.simulations
    config.player.full_search_prob = 1.0
    config.inference.max_batch_size = args.infer_batch
    predict_seed, train_seed = np.random.SeedSequence(seed).spawn(2)
    gpu = SimulatedGPU(args)
    predict = SimulatedPredictor(np.random.default_rng(predict_seed), gpu)
    rng = np.random.default_rng(train_seed)
    with SelfplayEngine(config, predict) as engine:
        data = ReinforcementLoader(engine.try_samples, args.train_batch, 2**63 - 1,
                                   capacity=max(8192, args.train_batch), min_size=args.train_batch,
                                   pull_size=args.train_batch)
        if args.first_batch_timeout:
            batch = data.next_train_batch(timeout=args.first_batch_timeout)
            if batch is None:
                raise SystemExit(f"{games} games: no training batch within {args.first_batch_timeout}s")
            random_train_step(batch, rng, gpu)
        consume(data, engine, args.warmup, rng, gpu)
        return consume(data, engine, args.seconds, rng, gpu)


def report(**fields):
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v
                      for k, v in fields.items()}), flush=True)


def main():
    args = parse_args()
    report(**vars(args), tokio_workers=os.getenv("TOKIO_WORKER_THREADS", "default"),
           timeout_ms=cfg.InferenceConfig.timeout_ms)
    results = {games: [] for games in args.parallel_games}
    for i in range(args.rounds):
        order = args.parallel_games if i % 2 == 0 else reversed(args.parallel_games)
        for games in order:
            row = measure(args, games, args.seed + i)
            results[games].append(row)
            report(round=i + 1, games=games, **row)

    speeds = {}
    for games, rows in results.items():
        summary = {key: median(row[key] for row in rows) for key in rows[0]}
        report(median_games=games, rounds_with_training=sum(row["steps"] > 0 for row in rows),
               **summary)
        speeds[games] = summary["moves_s"]
    best = max(speeds, key=speeds.__getitem__)
    if speeds[best] == 0:
        raise SystemExit("No moves recorded. Increase --seconds or reduce --simulations.")
    report(fastest_games=best, moves_s=speeds[best],
           smallest_within_5_percent=min(g for g, v in speeds.items() if v >= .95 * speeds[best]))


if __name__ == "__main__":
    main()
