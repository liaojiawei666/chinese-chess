"""固定开局与预先打乱的动态队列。按评估步数取片，重试和续训不移动游标。"""
import json
import re

import config as cfg
from split_supervised import mirror

PER_ROUND = 64
QUEUE = cfg.DATA_DIR / "arena/queue.json"


def position(row):
    board, turn, *_ = row["fen"].split()
    cells = re.sub("[1-9]", lambda m: "." * int(m[0]), board.replace("/", ""))
    if len(cells) != 90 or turn != "w":
        raise ValueError("Arena 需要红方行棋的完整棋盘")
    return bytes(".KABNRCPkabnrcp".index(c) for c in cells) + b"\xff"


def sample_key(sample):
    # 旧版 split-v1 用 0 表示红方，当前 Rust 编码为 i8(-1)。
    return bytes(sample[:90]) + b"\xff" if sample[90] == 0 else bytes(sample[:91])


def exclusions(rows):
    keys = set()
    for row in rows:
        key = position(row)
        if key in keys:
            raise ValueError("Arena 开局重复或镜像重复")
        keys.update((key, mirror(key)))
    return keys


def queue():
    rows = json.loads(QUEUE.read_text())
    extra = cfg.MODEL_DIR / "arena_extra.json"
    if extra.exists():
        rows.extend(json.loads(extra.read_text()))
    return rows


def fixed():
    return json.loads(cfg.ARENA_OPENINGS.read_text())


def prepare(options):
    # 在训练开始前一次性预留整轮训练所需的全部开局，使后续补充局面也受过滤保护。
    rounds = int(options.max_samples * cfg.REUSE_RATIO / options.train_batch_size) // cfg.ARENA_INTERVAL
    required = max(0, rounds - 1) * PER_ROUND
    rows = queue()
    if len(rows) < required:
        from generate_openings import extend_queue
        extend_queue(options, fixed() + rows, required - len(rows))
    return exclusions(fixed() + queue())


def select(step):
    index = max(0, step // cfg.ARENA_INTERVAL - 2)
    start = index * PER_ROUND
    dynamic = queue()[start:start + PER_ROUND]
    offset = index % 2 * PER_ROUND
    anchor = fixed()[offset:offset + PER_ROUND]
    if len(dynamic) != PER_ROUND or len(anchor) != PER_ROUND:
        raise ValueError("Arena 开局不足，请在训练开始前补充队列")
    # 对手不同的时候，前后半场各分到 32 个固定、32 个动态开局。
    return [dict(row, kind=kind) for a, b in zip(anchor, dynamic, strict=True)
            for row, kind in ((a, "fixed"), (b, "dynamic"))]
