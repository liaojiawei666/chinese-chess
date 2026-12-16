"""按完整棋局拆分，验证时排除训练侧出现过的局面（含左右镜像）。"""
import argparse
import hashlib
import json
from pathlib import Path
from struct import Struct, unpack_from

FRAME_LENGTH = Struct("<I")
SAMPLE_SIZE = Struct("<H")


def iter_samples(data):
    batch = memoryview(data)
    offset = 0
    while offset < len(batch):
        (sample_size,) = SAMPLE_SIZE.unpack_from(batch, offset)
        sample_end = offset + sample_size
        if sample_size <= SAMPLE_SIZE.size or sample_end > len(batch):
            raise ValueError("训练样本长度无效")
        yield batch[offset + SAMPLE_SIZE.size : sample_end]
        offset = sample_end


def samples(path):
    with path.open("rb") as stream:
        while header := stream.read(FRAME_LENGTH.size):
            size, = FRAME_LENGTH.unpack(header)
            data = stream.read(size)
            if not size or len(data) != size:
                raise ValueError("损坏的样本帧")
            yield from iter_samples(data)


def games(path):
    game = []
    for sample in samples(path):
        if not sample[92] and game:
            yield game
            game = []
        if sample[92] != min(len(game), 6):
            raise ValueError("棋局历史不连续")
        game.append(bytes(sample))
    if game:
        yield game


def key(sample):
    return sample[:91]


def mirror(board):
    return b"".join(board[i:i+9][::-1] for i in range(0, 90, 9)) + board[90:]


def write_frame(stream, rows):
    data = b"".join(SAMPLE_SIZE.pack(len(row) + SAMPLE_SIZE.size) + row for row in rows)
    stream.write(FRAME_LENGTH.pack(len(data)))
    stream.write(data)


def split(source, directory):
    from arena_openings import exclusions, fixed, queue, sample_key
    reserved = exclusions(fixed() + queue())
    directory.mkdir(parents=True, exist_ok=False)
    held = []
    train = directory / "train.bin"
    counts = dict(train_games=0, train_samples=0, held_games=0, held_samples=0, validation_samples=0)
    with train.open("wb") as out:
        for game in games(source):
            if any(sample_key(row) in reserved for row in game):
                counts["arena_excluded_games"] = counts.get("arena_excluded_games", 0) + 1
                continue
            # 相同棋局始终分到同一侧，忽略胜负标签。
            digest = hashlib.sha256(b"".join(map(key, game))).digest()
            if int.from_bytes(digest[:8], "little") % 100 == 0:
                held.append(game)
                counts["held_games"] += 1
                counts["held_samples"] += len(game)
            else:
                write_frame(out, game)
                counts["train_games"] += 1
                counts["train_samples"] += len(game)

    unique = {key(x) for game in held for x in game}
    unique.update(map(mirror, list(unique)))
    for x in samples(train):
        unique.discard(bytes(key(x)))
    with (directory / "validation.bin").open("wb") as out, (
        directory / "history.jsonl"
    ).open("w") as history:
        for game in held:
            moves = []
            rows = []
            for x in game:
                if x[92]:
                    moves.append(unpack_from("<H", x, 93)[0])
                board = key(x)
                if board in unique and mirror(board) in unique:
                    rows.append(x)
                    history.write(json.dumps(moves) + "\n")
            if rows:
                write_frame(out, rows)
                counts["validation_samples"] += len(rows)
    if not counts["validation_samples"] or not counts["train_samples"]:
        raise ValueError("切分后存在空数据集")
    (directory / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    split(args.source, args.directory)
