"""固定同一组监督局面，比较网络和不同搜索设置与 Pikafish 软标签的距离。"""
import argparse
import json
import random
import struct
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import config as cfg
from inference import infer
from split_supervised import samples
from validate import unpack_batch, load_model


def search(model, device, histories, config):
    binary = cfg.ROOT / "local/target/release" / "examples/validation_search"
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        proc.stdin.write(json.dumps([asdict(config), histories]).encode() + b"\n")
        proc.stdin.flush()
        while True:
            size, = struct.unpack("<I", proc.stdout.read(4))
            if not size:
                break
            actions, = struct.unpack("<I", proc.stdout.read(4))
            offsets = np.frombuffer(proc.stdout.read(4 * (size + 1)), "<u4")
            raw = proc.stdout.read(size * cfg.STATE_CHANNELS * cfg.SQUARES)
            states = np.frombuffer(raw, np.int8).copy().reshape(size, cfg.STATE_CHANNELS, 10, 9)
            ids = np.frombuffer(proc.stdout.read(2 * actions), "<u2")
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                probs, values = infer(model, states, offsets, ids, device, torch.bfloat16 if device.type == "cuda" else torch.float32)
            proc.stdin.write(torch.cat((values, probs)).cpu().numpy().astype("<f4").tobytes())
            proc.stdin.flush()
        return json.load(proc.stdout)


def metrics(prob, target, legal):
    hit = target.gather(1, prob.argmax(1, keepdim=True)) == target.amax(1, keepdim=True)
    missing = (target * (prob == 0)).sum(1)
    # 对所有策略混入 1% 合法着均匀分布，避免未访问的走法导致无穷交叉熵。
    smooth = 0.99 * prob + 0.01 * legal / legal.sum(1, keepdim=True)
    ce = -(target * smooth.clamp_min(1e-30).log()).sum(1)
    return torch.stack([ce, hit.flatten(), missing], 1).cpu().numpy()


@torch.inference_mode()
def compare(directory, weights, count, settings):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(weights, device)
    lines = (directory / "history.jsonl").read_text().splitlines()
    binary = cfg.ROOT / "local/target/release" / "examples/validation_search"
    data = json.dumps([asdict(cfg.MctsPlayerConfig()), list(map(json.loads, lines))])
    boards = json.loads(subprocess.check_output([binary, "--check"], input=data.encode()))
    rows = list(samples(directory / "validation.bin"))
    if len(rows) != len(lines):
        raise ValueError("历史与局面数量不一致")
    valid = []
    for i, board in enumerate(boards):
        if board is not None:
            if bytes(board) != rows[i][:90]:
                raise ValueError(f"复盘局面错误 {i}")
            valid.append(i)
    indices = random.Random(42).sample(valid, count)
    print(json.dumps(dict(available=len(valid), terminal=len(lines)-len(valid))), flush=True)
    scores = {}
    for start in range(0, count, 1024):
        ids = indices[start:start + 1024]
        histories = [json.loads(lines[i]) for i in ids]
        x, legal, target, _ = unpack_batch([rows[i] for i in ids], device)
        logits, _ = model(x)
        prior = logits.masked_fill(~legal, -torch.inf).softmax(1)
        scores.setdefault("network", []).append(metrics(prior, target, legal))
        for setting in settings:
            config = cfg.MctsPlayerConfig(num_simulations=int(setting.split("-")[0]))
            if not setting.endswith("-noise"):
                config.dirichlet_fraction = config.min_dirichlet_fraction = 0.
            visits = search(model, device, histories, config)
            weights_np = np.zeros(tuple(target.shape), np.float32)
            for i, pairs in enumerate(visits):
                for action, n in pairs:
                    weights_np[i, action] = n
            prob = torch.from_numpy(weights_np).to(device)
            if prob[~legal].any() or (prob.sum(1) == 0).any():
                raise ValueError("搜索走法或访问次数异常")
            prob /= prob.sum(1, keepdim=True)
            scores.setdefault(setting, []).append(metrics(prob, target, legal))
        results = {k: dict(zip(("ce", "top1", "missing_mass"),
                               np.concatenate(v).mean(0, dtype=np.float64).tolist()))
                   for k, v in scores.items()}
        print(json.dumps(dict(weights=str(weights), count=min(count, start + 1024),
                              results=results)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--settings", nargs="+", default=["256", "256-noise", "1024"])
    args = parser.parse_args()
    compare(**vars(args))
