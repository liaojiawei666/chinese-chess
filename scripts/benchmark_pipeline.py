"""Benchmark replay through optimizer, including self-play for reinforcement."""
import argparse
import json
from itertools import islice
from tempfile import NamedTemporaryFile
import time
from pathlib import Path

import torch

from benchmark_network import PolicyValueNet, cfg, positive
from train_data import ReplayConfig, TrainData
from inference import Predictor
from split_supervised import samples, write_frame
from train import learning_rate, train_step


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("mode", choices=["supervised", "reinforcement"])
    parser.add_argument("--data", type=Path, default=cfg.DATA_DIR / "supervised/split-v1/train.bin")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--blocks", type=positive, default=cfg.RESIDUAL_BLOCKS)
    parser.add_argument("--channels", type=positive, default=cfg.HIDDEN_CHANNELS)
    parser.add_argument("--train-batch-size", "--train-batch", type=positive, default=256)
    parser.add_argument("--infer-batch-size", "--infer-batch", type=positive, default=1024)
    parser.add_argument("--parallel-games", type=positive, default=2048)
    parser.add_argument("--simulations", type=positive, default=128)
    parser.add_argument("--replay-buffer", "--buffer-capacity", type=positive, default=8192)
    parser.add_argument("--min-replay-size", type=positive)
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--total-samples", "--max-samples", type=positive,
                       help="stop after this many new samples, disabling the time limit")
    limit.add_argument("--seconds", type=positive, help="reinforcement duration (default 60 s)")
    parser.add_argument("--frame-size", type=positive, default=256)
    args = parser.parse_args(argv)
    if args.mode == "supervised":
        if args.seconds is not None:
            parser.error("--seconds only applies to reinforcement")
        args.total_samples = args.total_samples or 65536
    elif args.total_samples is None:
        args.seconds = args.seconds or 60
    args.min_replay_size = args.min_replay_size or args.train_batch_size
    capacity = min(args.replay_buffer, args.total_samples or args.replay_buffer)
    if not args.train_batch_size <= args.min_replay_size <= capacity:
        parser.error("require train batch <= min replay size <= min(buffer capacity, total samples)")
    return args


def make_data(args, config=None, predict=None):
    params = ReplayConfig(args.replay_buffer, args.min_replay_size, args.train_batch_size,
              cfg.REUSE_RATIO, cfg.MIRROR_PROBABILITY, args.total_samples or (2**63 - 1))
    if args.mode == "reinforcement":
        return TrainData(replay=params, selfplay=config, predict=predict)
    first = next(samples(args.data), None)
    if first is None:
        raise ValueError("empty supervised file")
    if first[cfg.SQUARES] != 0:
        return TrainData(replay=params, supervised=args.data)

    # Legacy files start with red encoded as 0. Rust opens its own file
    # descriptor, so the temporary name can be unlinked after construction.
    print("Preparing legacy supervised data (red 0 -> -1) before timing", flush=True)
    with NamedTemporaryFile() as out:
        rows = []
        for sample in islice(samples(args.data), args.total_samples):
            row = bytearray(sample)
            if row[cfg.SQUARES] == 0:
                row[cfg.SQUARES] = 255
            rows.append(row)
            if len(rows) == 1024:
                write_frame(out, rows)
                rows.clear()
        if rows:
            write_frame(out, rows)
        out.flush()
        return TrainData(replay=params, supervised=Path(out.name))


def main():
    args = parse_args()
    options = cfg.RunConfig(blocks=args.blocks, channels=args.channels,
                            train_batch_size=args.train_batch_size, max_samples=args.total_samples or cfg.MAX_SAMPLES,
                            parallel_games=args.parallel_games, infer_batch_size=args.infer_batch_size,
                            simulations=args.simulations)
    options.apply()
    config = options.selfplay()
    config.train_sample_batch_size = args.frame_size
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    torch.manual_seed(42)
    model = PolicyValueNet()
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.to(device, memory_format=torch.channels_last).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    predictor = Predictor(model, device, dtype)
    data = make_data(args, config, predictor)
    print(json.dumps(dict(vars(args), gpu=torch.cuda.get_device_name(), dtype=str(dtype),
                          reuse=cfg.REUSE_RATIO), default=str), flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = last = time.perf_counter()
    steps = 0
    with data:
        while not data.finished:
            now = time.perf_counter()
            if args.seconds and now - start >= args.seconds:
                break
            if now - last >= 10:
                stats = data.stats()
                moves = ""
                if data.needs_selfplay:
                    count = stats.moves_played
                    moves = f" moves={count} moves_s={count / (now - start):.1f}"
                print(f"{now-start:.1f}s received={data.received_samples} steps={steps} "
                      f"positions={stats.inference_positions}{moves}", flush=True)
                last = now
            batch = data.next_batch(timeout=.1)
            if batch is None:
                continue
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(data.received_samples)
            losses = train_step(model, optimizer, batch, device, dtype)
            steps += 1
            if data.needs_selfplay and steps % cfg.MODEL_PUBLISH_INTERVAL == 0:
                predictor.update(model)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        stats = data.stats()
        moves_played = stats.moves_played
        batches, positions = stats.inference_batches, stats.inference_positions
        peak = torch.cuda.max_memory_allocated() / 2**20
    if (not steps and not args.seconds) or (steps and not torch.stack(losses).isfinite().all()):
        raise RuntimeError("no training steps or non-finite loss")
    result = dict(seconds=round(seconds, 3), steps=steps, received=data.received_samples,
                  sampled=stats.sampled_samples, new_samples_s=round(data.received_samples/seconds, 1),
                  train_sps=round(stats.sampled_samples/seconds, 1), peak_mib=round(peak, 1))
    if data.needs_selfplay:
        result.update(moves=moves_played, moves_s=round(moves_played / seconds, 1),
                      games=stats.session_games, positions_s=round(positions/seconds, 1),
                      mean_batch=round(positions/max(1, batches), 1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
