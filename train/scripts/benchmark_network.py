"""Measure steady-state network throughput with inputs resident on CUDA."""
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from model import build_model


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def measure(args, batch):
    torch.manual_seed(42)
    training = args.mode == "train"
    model = build_model(cfg.ModelConfig(args.arch, blocks=args.blocks, channels=args.channels)).to(
        "cuda", memory_format=torch.channels_last
    ).train(training)
    features = torch.empty(
        (batch, cfg.INPUT_CHANNELS, cfg.HEIGHT, cfg.WIDTH),
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last,
    ).bernoulli_(0.025)
    if training:
        from training.step import train_features

        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.MIN_LEARNING_RATE,
                                      weight_decay=cfg.WEIGHT_DECAY)
        mask = torch.zeros(batch, cfg.ACTION_SIZE, device="cuda", dtype=torch.bool)
        mask.scatter_(1, torch.randint(cfg.ACTION_SIZE, (batch, 40), device="cuda"), True)
        targets = mask.float() / mask.sum(1, keepdim=True)
        wdl = torch.randint(3, (batch,), device="cuda")

        def step():
            return train_features(model, optimizer, features, mask, targets, wdl)
    else:
        def step():
            return model(features)

    def timed(count):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(count):
            step()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / count

    # Calibrate a fixed iteration count to avoid synchronizing each batch.
    with torch.inference_mode(not training), torch.autocast("cuda", enabled=not training,
                                                            dtype=torch.bfloat16):
        timed(10)
        count = max(1, round(args.seconds / timed(10)))
        torch.cuda.reset_peak_memory_stats()
        seconds = statistics.median(timed(count) for _ in range(args.rounds))
        peak = torch.cuda.max_memory_allocated() / 2**20
        if not all(t.isfinite().all().item() for t in step()):
            raise RuntimeError("non-finite output")
    return seconds, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "infer"))
    parser.add_argument("--arch", choices=cfg.ARCHITECTURES, default=cfg.DEFAULT_ARCH)
    parser.add_argument("--batch", nargs="+", type=positive, default=[128, 256, 512, 1024])
    parser.add_argument("--blocks", type=positive, default=cfg.RESIDUAL_BLOCKS)
    parser.add_argument("--channels", type=positive, default=cfg.HIDDEN_CHANNELS)
    parser.add_argument("--seconds", type=positive, default=5, help="approximate seconds per round")
    parser.add_argument("--rounds", type=positive, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("requires CUDA with BF16 support")
    print(torch.cuda.get_device_name(), args.mode, args.arch, f"{args.blocks}x{args.channels}", "BF16")
    unit = "samples/s" if args.mode == "train" else "positions/s"
    print(f"batch   ms/batch   {unit:>12}    change   peak_MiB")
    rates = {}
    for batch in sorted(set(args.batch)):
        torch.cuda.empty_cache()
        try:
            seconds, peak = measure(args, batch)
        except torch.cuda.OutOfMemoryError:
            print(f"{batch:5}   OOM")
            continue
        rate = batch / seconds
        change = f"{rate / rates[max(rates)] - 1:+.1%}" if rates else "-"
        rates[batch] = rate
        print(f"{batch:5}   {seconds * 1000:8.2f}   {rate:12.1f}   {change:>7}   {peak:8.1f}", flush=True)
    if not rates:
        parser.error("all batches ran out of memory")
    threshold = 0.95 * max(rates.values())
    print("Smallest batch at >=95% of peak:", min(b for b in rates if rates[b] >= threshold))


if __name__ == "__main__":
    main()
