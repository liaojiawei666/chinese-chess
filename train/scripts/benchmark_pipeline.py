"""Benchmark replay through optimizer, including self-play for reinforcement."""
import argparse
import json
import time
from pathlib import Path

import torch

from benchmark_network import positive
import config as cfg
from model import build_model, weights
from selfplay import SelfplayEngine
from data.reinforcement import ReinforcementLoader
from inference import Predictor
from training.step import learning_rate, train_step
from data.supervised import SupervisedLoader


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("mode", choices=["supervised", "reinforcement"])
    parser.add_argument("--data", type=Path, default=cfg.DATA_DIR / "supervised/train.bin")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--arch", choices=cfg.ARCHITECTURES, default=cfg.DEFAULT_ARCH)
    parser.add_argument("--blocks", type=positive, default=cfg.RESIDUAL_BLOCKS)
    parser.add_argument("--channels", type=positive, default=cfg.HIDDEN_CHANNELS)
    parser.add_argument("--train-batch-size", "--train-batch", type=positive, default=cfg.TRAIN_BATCH_SIZE)
    parser.add_argument("--infer-batch-size", "--infer-batch", type=positive, default=1024)
    parser.add_argument("--parallel-games", type=positive, default=None, help="default: --infer-batch-size * input slots")
    parser.add_argument("--simulations", type=positive, default=128)
    parser.add_argument("--replay-buffer", "--buffer-capacity", type=positive, default=8192)
    parser.add_argument("--min-replay-size", type=positive)
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--total-samples", "--max-samples", type=positive,
                       help="stop after this many new samples, disabling the time limit")
    limit.add_argument("--seconds", type=positive, help="reinforcement duration (default 60 s)")
    parser.add_argument("--frame-size", type=positive, default=256)
    args = parser.parse_args(argv)
    if args.parallel_games is None:
        args.parallel_games = cfg.default_parallel_games(args.infer_batch_size)
    if args.mode == "supervised":
        if args.seconds is not None:
            parser.error("--seconds only applies to reinforcement")
        args.total_samples = args.total_samples or 65536
    elif args.total_samples is None:
        args.seconds = args.seconds or 60
    args.min_replay_size = args.min_replay_size or args.train_batch_size
    capacity = min(args.replay_buffer, args.total_samples or args.replay_buffer)
    if args.mode == "reinforcement" and not args.train_batch_size <= args.min_replay_size <= capacity:
        parser.error("require train batch <= min replay size <= min(buffer capacity, total samples)")
    return args


def make_data(args, try_samples=None):
    if args.mode == "supervised":
        return SupervisedLoader(args.data, args.train_batch_size, limit=args.total_samples)
    return ReinforcementLoader(try_samples, args.train_batch_size, args.total_samples or (2**63 - 1),
                               capacity=args.replay_buffer, min_size=args.min_replay_size,
                               pull_size=args.frame_size)


def main():
    args = parse_args()
    options = cfg.RunConfig(arch=args.arch, blocks=args.blocks, channels=args.channels,
                            train_batch_size=args.train_batch_size,
                            parallel_games=args.parallel_games, infer_batch_size=args.infer_batch_size,
                            simulations=args.simulations, fast_simulations=args.simulations,
                            full_search_prob=1.0)
    config = options.selfplay()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    torch.manual_seed(42)
    if args.weights:
        model = weights.load_model(args.weights)
    else:
        model = build_model(options.model_config)
    model.to(device, memory_format=torch.channels_last).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    engine = SelfplayEngine(config, Predictor(model, device, dtype))
    data = make_data(args, engine.try_samples)
    print(json.dumps(dict(vars(args), gpu=torch.cuda.get_device_name(), dtype=str(dtype),
                          reuse=cfg.REUSE_RATIO), default=str), flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = last = time.perf_counter()
    steps = 0
    with engine:
        while not data.finished:
            now = time.perf_counter()
            if args.seconds and now - start >= args.seconds:
                break
            if now - last >= 10:
                stats = engine.stats()
                moves = ""
                if args.mode == "reinforcement":
                    count = stats.moves
                    moves = f" moves={count} moves_s={count / (now - start):.1f}"
                print(f"{now-start:.1f}s received={data.received_samples} steps={steps} "
                      f"positions={stats.inference_positions}{moves}", flush=True)
                last = now
            batch = data.next_train_batch(timeout=.1) if args.mode == "reinforcement" else data.next_train_batch()
            if batch is None:
                continue
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(data.progress)
            losses = train_step(model, optimizer, batch, device, dtype)
            steps += 1
            if args.mode == "reinforcement" and steps % cfg.MODEL_SYNC_INTERVAL == 0:
                engine.update(model)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        stats = engine.stats()
        moves_played = stats.moves
        batches, positions = stats.inference_batches, stats.inference_positions
        peak = torch.cuda.max_memory_allocated() / 2**20
    if (not steps and not args.seconds) or (steps and not torch.stack(losses).isfinite().all()):
        raise RuntimeError("no training steps or non-finite loss")
    result = dict(seconds=round(seconds, 3), steps=steps, received=data.received_samples,
                  sampled=data.sampled_samples, new_samples_s=round(data.received_samples/seconds, 1),
                  train_sps=round(data.sampled_samples/seconds, 1), peak_mib=round(peak, 1))
    if args.mode == "reinforcement":
        result.update(moves=moves_played, moves_s=round(moves_played / seconds, 1),
                      games=stats.games, positions_s=round(positions/seconds, 1),
                      mean_batch=round(positions/max(1, batches), 1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
