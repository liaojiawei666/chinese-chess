"""将去重的 Pikafish 标注和逐局棋谱合成自对弈格式的训练帧。"""
import argparse
import json
import math
import random
import struct
import sys
from itertools import islice, zip_longest
from pathlib import Path

from chess_engine import replay_positions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))

import config as cfg

FRAME_LENGTH = struct.Struct("<I")
POSITION = struct.Struct(f"<{cfg.SQUARES}sbBB" + "HB" * (cfg.HISTORY - 1) + "H")


def action_id(move: str) -> int:
    def square(file, rank):
        return (cfg.HEIGHT - 1 - int(rank)) * cfg.WIDTH + ord(file) - ord("a")

    return square(*move[:2]) * cfg.SQUARES + square(*move[2:])


def batched(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def policy(moves, temperature):
    """胜杀优先，必败时延迟失败，普通评分按行棋方视角做 softmax。"""
    wins = [(mv, s) for mv, kind, s in moves if kind == "mate" and s > 0]
    scores = [(mv, s) for mv, kind, s in moves if kind == "cp"]
    if wins or not scores:
        mv, _ = min(wins or [(mv, s) for mv, _, s in moves], key=lambda pair: pair[1])
        return [(action_id(mv), 1.0)]
    best = max(s for _, s in scores)
    weights = [(action_id(mv), math.exp((s - best) / temperature)) for mv, s in scores]
    total = sum(w for _, w in weights)
    return [(action, w / total) for action, w in weights if w > 0]


def load_labels(directory, temperature):
    labels = []
    for path in sorted(directory.glob("[0-9]*.jsonl")):
        with path.open() as rows:
            for line in rows:
                row = json.loads(line)
                if row["id"] != len(labels):
                    raise ValueError(f"标注缺失，期望 ID {len(labels)}")
                labels.append(b"".join(struct.pack("<Hf", *pair) for pair in policy(row["moves"], temperature)))
    if len(labels) * 91 != (directory / "boards.bin").stat().st_size:
        raise ValueError("标注尚未全部完成")
    return labels


def game_rows(root, directory):
    for source in ("wxf", "dpxq"):
        with (root / "games" / f"{source}.json").open() as games, (
            directory / f"{source}.ids.jsonl"
        ).open() as indices:
            rows = (line.rstrip(",\n") for line in games if line.startswith("{"))
            yield from zip_longest(rows, indices, fillvalue="")


def replay(rows, labels):
    games = [json.loads(row) for row, _ in rows]
    data = replay_positions(games, supervised=True)
    offset = 0
    for game, (_, ids) in zip(games, rows):
        result = {"red": 1, "draw": 0, "black": -1}[game["winner"]]
        indices = json.loads(ids)
        if len(indices) != len(game["moves"]):
            raise ValueError("棋谱与标注长度不符")
        for index in indices:
            position = POSITION.unpack_from(data, offset)
            side, count = position[1], position[-1]
            if side not in (cfg.RED, cfg.BLACK):
                raise ValueError("invalid side to move")
            end = offset + POSITION.size + 2 * count
            legal = struct.unpack_from(f"<{count}H", data, offset + POSITION.size)
            label = labels[index]
            if any(action not in legal for action, _ in struct.iter_unpack("<Hf", label)):
                raise ValueError(f"局面 {index} 存在非法标注")
            sample = data[offset:end] + label + struct.pack("<f", -result if side == cfg.BLACK else result)
            yield struct.pack("<H", len(sample) + 2) + sample
            offset = end
    if offset != len(data):
        raise ValueError("复盘局面数不符")


def build(root, directory, output, temperature):
    labels = load_labels(directory, temperature)
    rows = list(game_rows(root, directory))
    random.Random(0).shuffle(rows)
    temporary = output.with_suffix(".part")
    total = 0
    with temporary.open("wb") as stream:
        for chunk in batched(rows, 256):
            for samples in batched(replay(chunk, labels), 1024):
                frame = b"".join(samples)
                stream.write(FRAME_LENGTH.pack(len(frame)))
                stream.write(frame)
                total += len(samples)
    temporary.replace(output)
    print(f"{len(rows)} 局，{total} 条样本，写入 {output}")


if __name__ == "__main__":
    default = cfg.ROOT / "local/supervised"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default)
    parser.add_argument("--output", type=Path, default=cfg.DATA_DIR / "supervised/train.bin")
    parser.add_argument("--temperature", type=float, default=30.0)
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("温度必须是正数")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build(args.root, args.root / "policy10k", args.output, args.temperature)
