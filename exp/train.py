"""在仓库根目录运行 PYTHONPATH=train .venv/bin/python -m exp.train --steps 10"""
import argparse
import time
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F

from .dataset import batches
from .evaluate import evaluate
from .model import MoveTransformer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/xiaozu/data/positions"))
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--encoder-layers", type=int, default=4)
    parser.add_argument("--decoder-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--hours", type=float, help="总时间上限，到时保存当前权重并退出")
    parser.add_argument("--steps", type=int, help="每轮最多训练的批数")
    parser.add_argument("--eval-batches", type=int, help="默认验证全部连续局面")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp32", action="store_true", help="关闭 BF16 混合精度训练")
    parser.add_argument("--output", type=Path, default=Path("local/experiment/model.pt"))
    args = parser.parse_args()
    if args.epochs < 1 or (args.hours is not None and args.hours <= 0):
        parser.error("轮数和时间预算必须为正")
    start = time.monotonic()
    deadline = start + args.hours * 3600 if args.hours else float("inf")
    torch.manual_seed(42)
    device = torch.device(args.device)
    use_bf16 = False
    if device.type == "cuda" and not args.fp32:
        with torch.cuda.device(device):
            use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    print("device", torch.cuda.get_device_name(device) if device.type == "cuda" else device,
          "precision", "BF16 AMP" if use_bf16 else "FP32")
    config = dict(length=args.length, dim=args.dim, heads=args.heads,
                  encoder_layers=args.encoder_layers, decoder_layers=args.decoder_layers)
    if min(config.values()) < 1 or args.dim % args.heads:
        parser.error("模型参数必须为正，dim 必须能被 heads 整除")
    model = MoveTransformer(**config).to(args.device)
    print(config, "parameters", sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    step = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        first = step
        stream = batches(args.data, args.length, args.batch_size)
        for batch in islice(stream, args.steps):
            step += 1
            *inputs, target = (x.to(args.device) for x in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(*inputs)
                loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-100)
            loss.backward()
            optimizer.step()
            if step == first + 1 or step % 100 == 0:
                print(f"epoch={epoch} step={step} loss={loss.item():.4f} "
                      f"elapsed={time.monotonic()-start:.1f}s", flush=True)
            if time.monotonic() >= deadline:
                break
        if step == first:
            raise ValueError("没有可训练的连续局面")
        expired = time.monotonic() >= deadline
        path = args.output
        if expired or epoch < args.epochs:
            suffix = f"step{step}" if expired else f"epoch{epoch}"
            path = path.with_name(f"{path.stem}-{suffix}{path.suffix}")
        torch.save(dict(model=model.state_dict(), config=config, length=args.length,
                        step=step, epoch=epoch), path)
        print("saved", path, flush=True)
        if expired:
            print("训练达到时间上限")
            return
        metrics = evaluate(model, args.data, args.length, args.batch_size,
                           args.eval_batches, deadline=deadline)
        if metrics is None:
            print("验证达到时间上限")
            return
        print(metrics, flush=True)


if __name__ == "__main__":
    main()
