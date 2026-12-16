"""固定自对弈池的 2×2 对照。PYTHONPATH=src，输出目录与正式训练分离。"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import config as cfg
from checkpoint import atomic_save
from evaluation import arena_config, evaluate
from split_supervised import samples
from train import train_step
from chess_engine import unpack_samples
from validate import load_model, validate

DEVICE = torch.device("cuda")
STEPS = 4096
BATCH = 256
GROUPS = {"high_rl": (0.0009, 0), "high_mix": (0.0009, 64),
          "low_rl": (0.0001, 0), "low_mix": (0.0001, 64)}


def batches(pool, teacher, mixed, seed):
    # 每组使用相同的自对弈排列和翻转掩码，混合组替换每批最后 64 个局面。
    rng = np.random.default_rng(seed)
    indices = np.concatenate([rng.permutation(len(pool)) for _ in range(2)]).reshape(STEPS, BATCH)
    labels = rng.permutation(len(teacher)).reshape(STEPS, 64)
    flips = rng.random(indices.shape) < cfg.MIRROR_PROBABILITY
    for step, ids in enumerate(indices):
        rows = [pool[i] for i in ids[:BATCH-mixed]]
        rows.extend(teacher[i] for i in labels[step, :mixed])
        yield unpack_samples(rows, flips[step].tolist())


def report(directory, name, step, metrics):
    entry = json.dumps(dict(group=name, step=step, **metrics))
    with (directory / "metrics.jsonl").open("a") as stream:
        print(entry, file=stream)
    print(time.ctime(), entry, flush=True)


def fit(directory, base, validation, pool, teacher, name, seed):
    lr, mixed = GROUPS[name]
    random.seed(seed)
    torch.manual_seed(seed)
    model = load_model(base, DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.WEIGHT_DECAY)
    for step, batch in enumerate(batches(pool, teacher, mixed, seed), 1):
        train_step(model, optimizer, batch, DEVICE, torch.bfloat16)
        if step % 1024 == 0:
            model.eval()
            metrics = validate(model, validation, DEVICE)
            report(directory, name, step, metrics)
            atomic_save(model.state_dict(), directory / f"{name}_{step}.pt")
            model.train()


def arena(directory, base, name, opponent="base", candidate=None, step=STEPS):
    config = arena_config()
    model = load_model(candidate or directory / f"{name}_{STEPS}.pt", DEVICE)
    reference = load_model(base if opponent == "base" else directory / f"{opponent}_{STEPS}.pt", DEVICE)
    games = evaluate(model, DEVICE, torch.bfloat16, config, reference)
    for g, case in zip(games, config.endgames, strict=True):
        g.update(fen=case.fen, model_side=case.winner)
    assert len(games) == 256 and config.player.num_simulations == 128
    values = [g["value"] for g in games]
    pairs = (np.array(values).reshape(-1, 2).mean(1) + 1) / 2
    bootstrap = np.random.default_rng(42).choice(pairs, (20000, len(pairs))).mean(1)
    metrics = dict(opponent=opponent, wins=values.count(1), draws=values.count(0),
                   losses=values.count(-1), score=pairs.mean(),
                   interval=np.quantile(bootstrap, [.025, .975]).tolist())
    path = directory / f"{name}_vs_{opponent}.json"
    path.write_text(json.dumps(dict(**metrics, games=games)))
    report(directory, name, step, metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--confirm", type=Path, help="换一套开局，复测得分最高组和对照组")
    args = parser.parse_args()
    directory = args.directory
    output = directory / f"seed_{args.seed}"
    output.mkdir(exist_ok=True)
    cfg.MODEL_DIR = output
    cfg.LOG_DIR = output / "logs"
    validation = directory / "validation.bin"
    pool = list(samples(directory / "frozen.bin"))[:STEPS * BATCH // 2]
    teacher = list(samples(directory / "mix.bin"))
    assert len(pool) == 524288 and len(teacher) == 262144
    report(output, "base", 0, validate(load_model(args.base, DEVICE), validation, DEVICE))
    for name in args.groups:
        if not (output / f"{name}_{STEPS}.pt").exists():
            fit(output, args.base, validation, pool, teacher, name, args.seed)
    for name in args.groups:
        if not (output / f"{name}_vs_base.json").exists():
            arena(output, args.base, name)
    if args.confirm:
        if args.confirm.resolve() == cfg.ARENA_OPENINGS.resolve():
            parser.error("复测应提供独立开局")
        scores = {name: json.loads((output / f"{name}_vs_base.json").read_text())["score"]
                  for name in args.groups}
        best = max(scores, key=scores.get)
        cfg.ARENA_OPENINGS = args.confirm
        confirmation = output / "confirmation"
        confirmation.mkdir(exist_ok=True)
        cfg.LOG_DIR = confirmation / "logs"
        for name in dict.fromkeys((best, "high_rl")):
            if name in scores and not (confirmation / f"{name}_vs_base.json").exists():
                arena(confirmation, args.base, name, candidate=output / f"{name}_{STEPS}.pt")


if __name__ == "__main__":
    main()
