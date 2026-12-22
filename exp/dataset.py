"""按 game_id 连续读取小卒棋谱，跨文件保留历史，按 played 逐步监督。"""
from functools import lru_cache
from pathlib import Path

import torch
from chess_engine import ChessGame
from torch.nn.utils.rnn import pad_sequence

BOS = 8100


@lru_cache(maxsize=8100)
def action(uci):
    def square(file, rank):
        return (9 - int(rank)) * 9 + ord(file) - ord("a")

    return square(*uci[:2]) * 90 + square(*uci[2:])


def records(path: Path, split):
    import pyarrow.parquet as pq

    files = sorted(path.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{path}/{split}-*.parquet")
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=4096, columns=["game_id", "ply", "played"]
        ):
            yield from zip(*(col.to_pylist() for col in batch.columns))


def windows(rows, length):
    current = None
    chunk = []
    for game_id, ply, played in rows:
        if game_id != current:
            if chunk:
                yield chunk
                chunk = []
            current = game_id
            game = ChessGame()
            previous = BOS
            expected = 0
        if ply != expected:
            raise ValueError(f"棋局 {game_id} 缺少第 {expected} 步")
        expected += 1
        # 两套规则对长捉等终局的判定可能不同，停在本引擎的终局。
        if game.is_terminal():
            continue
        state = game.state()
        target = action(played)
        legal = [action(m) for m in state["legal_moves"]]
        if target not in legal:
            raise ValueError(f"棋局 {game_id} 第 {ply} 步非法 {played}")
        chunk.append((state["board"], ply % 2, previous, legal, target))
        game.apply_move(played)
        previous = target
        if len(chunk) == length:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def collate(samples):
    # 右侧补齐，因果掩码保证有效步看不到 PAD。
    def column(index, pad=0):
        return pad_sequence([torch.tensor([row[index] for row in seq]) for seq in samples],
                            batch_first=True, padding_value=pad)

    legal = torch.zeros(len(samples), max(map(len, samples)), 8100, dtype=torch.bool)
    for i, seq in enumerate(samples):
        for j, row in enumerate(seq):
            legal[i, j, row[3]] = True
    return column(0), column(1), column(2), legal, column(4, -100)


def batches(path: Path, length: int, batch_size: int, split="train"):
    if min(length, batch_size) < 1:
        raise ValueError("窗口长度和批大小必须为正数")
    batch = []
    for sample in windows(records(path, split), length):
        batch.append(sample)
        if len(batch) == batch_size:
            yield collate(batch)
            batch = []
    if batch:
        yield collate(batch)
