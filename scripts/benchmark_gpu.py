"""Run from the repository root with PYTHONPATH=train. Never writes training checkpoints."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from train_data import TrainData, ReplayConfig

import config as cfg
from inference import Predictor
from network import PolicyValueNet
from train import train_step


def report(**metrics):
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=cfg.RUNS_DIR / "supervised/model.pt")
    parser.add_argument("--data", type=Path, default=cfg.DATA_DIR / "supervised/train.bin")
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    torch.manual_seed(42)
    report(gpu=torch.cuda.get_device_name(), torch=torch.__version__, dtype=str(dtype),
           weights=str(args.weights), batch=cfg.TRAIN_BATCH_SIZE)
    model = PolicyValueNet()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.to(device, memory_format=torch.channels_last).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.MIN_LEARNING_RATE,
                                  weight_decay=cfg.WEIGHT_DECAY)
    replay = TrainData(supervised=args.data)
    predictor = Predictor(model, device, dtype)
    def measure(name, seconds, source=None, search=None):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = search.stats() if search else None
        start = time.perf_counter()
        steps = 0
        losses = None
        while time.perf_counter() - start < seconds:
            if search:
                search.check()
            if source is None:
                time.sleep(.01)
                continue
            batch = source.next_batch(timeout=.01)
            if batch is None:
                if source.finished:
                    raise RuntimeError("supervised data exhausted")
                continue
            losses = train_step(model, optimizer, batch, device, dtype)
            steps += 1
            if search and (steps == 1 or steps % cfg.MODEL_SYNC_INTERVAL == 0):
                predictor.update(model)
        torch.cuda.synchronize()
        dt = time.perf_counter() - start
        after = search.stats() if search else None
        batches = after.inference_batches - before.inference_batches if search else 0
        positions = after.inference_positions - before.inference_positions if search else 0
        metrics = dict(name=name, seconds=round(dt, 3), steps=steps,
                       train_sps=round(steps * cfg.TRAIN_BATCH_SIZE / dt, 1),
                       positions_s=round(positions / dt, 1),
                       mean_batch=round(positions / max(batches, 1), 1),
                       peak_alloc_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                       peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
        if losses is not None:
            assert torch.isfinite(torch.stack(losses)).all()
            metrics["loss"] = round(sum(losses).item(), 4)
        report(**metrics)
        return metrics

    def series(name, **kwargs):
        results = [measure(name, args.seconds, **kwargs) for _ in range(args.rounds)]
        report(median=name, **{k: statistics.median(r[k] for r in results)
                              for k in ("train_sps", "positions_s", "mean_batch")})

    with replay:
        measure("train_warmup", 3, replay)
        series("train", source=replay)
        config = cfg.SelfplayConfig()
        report(games=config.num_parallel_games, simulations=config.player.num_simulations,
               inference_cap=config.inference.batch_size)
        with TrainData(selfplay=config, predict=predictor) as search:
            measure("search_warmup", 4, search=search)
            series("search", search=search)
            series("concurrent", source=replay, search=search)

    # Use fewer simulations to finish games in a short test. No supervised samples here.
    config.num_parallel_games = 128
    config.player.num_simulations = config.player.fast_simulations = 8
    config.player.full_search_prob = 1.0
    config.train_sample_batch_size = 256
    params = ReplayConfig(50000, 256, 256, 2, .5, cfg.MAX_SAMPLES)
    report(games=128, simulations=8, frame=256, warmup=256)
    with TrainData(replay=params, selfplay=config, predict=predictor) as live:
        measure("live_warmup", 12, live, live)
        rows, games = live.received_samples, live.stats().session_games
        result = measure("live", 20, live, live)
        report(new_samples=live.received_samples - rows, games=live.stats().session_games - games,
               new_samples_s=round((live.received_samples - rows) / result["seconds"], 1))
        assert result["steps"] > 0


if __name__ == "__main__":
    main()
