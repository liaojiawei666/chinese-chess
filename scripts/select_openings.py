"""用监督棋谱及 Pikafish 10k 节点标注生成固定的 Arena 开局。"""
import json
import random
import re
from chess_engine import replay_positions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "local/supervised"
LABELS = DATA / "policy10k"
START = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"


def board(fen):
    return re.sub(r"[1-9]", lambda m: "." * int(m[0]), fen.split()[0].replace("/", ""))


def canonical(position):
    mirror = "".join(position[i:i+9][::-1] for i in range(0, 90, 9))
    return min(position, mirror)


def square(coord):
    return (9 - int(coord[1])) * 9 + ord(coord[0]) - ord("a")


def candidates():
    for source in ("wxf", "dpxq"):
        with (DATA / f"games/{source}.json").open() as games, (LABELS / f"{source}.ids.jsonl").open() as ids:
            rows = (json.loads(s.rstrip(",\n")) for s in games if s.startswith("{"))
            for index, (game, line) in enumerate(zip(rows, ids, strict=True)):
                moves = game["moves"]
                if game["winner"] == "draw" and len(moves) >= 100 and game["fen"] == START:
                    yield source, index, moves[:16], json.loads(line)[:17]


def select(seed=42, excluded=()):
    rng = random.Random(seed)
    pool = list(candidates())
    rng.shuffle(pool)
    seen = {canonical(board(item["fen"])) for item in excluded}
    excluded_games = {(item["source"], item["game_index"]) for item in excluded}
    prefixes = set()
    for item in excluded:
        position = list(board(START))
        for move in item["moves"][:6]:
            a, b = square(move[:2]), square(move[2:])
            position[b], position[a] = position[a], "."
        prefixes.add(canonical("".join(position)))
    openings = []
    for source, index, moves, ids in pool:
        if (source, index) in excluded_games:
            continue
        # 只选红方行棋的局面，同一来源棋局最多选一个。
        ply = rng.choice([8, 10, 12, 14, 16])
        position = list(board(START))
        for step, move in enumerate(moves[:ply], 1):
            a, b = square(move[:2]), square(move[2:])
            position[b], position[a] = position[a], "."
            if step == 6:
                prefix = canonical("".join(position))
        key = canonical("".join(position))
        if key in seen or prefix in prefixes:
            continue
        # 每个标注分片连续存储 2048 个局面，ID 对应走下一步之前。
        shard, offset = divmod(ids[ply], 2048)
        path = LABELS / f"{shard * 2048:08}.jsonl"
        label = json.loads(path.read_bytes().splitlines()[offset])
        fen = label["fen"]
        if label["id"] != ids[ply] or board(fen) != "".join(position) or fen.split()[1] != "w":
            raise ValueError(f"棋谱与标注不一致: {source}/{index}")
        _, unit, cp = label["moves"][0]
        if unit != "cp" or abs(cp) > 30:
            continue
        openings.append(dict(fen=fen, moves=moves[:ply], score_cp=cp,
                             source=source, game_index=index, label_id=ids[ply]))
        seen.add(key)
        prefixes.add(prefix)
        if len(openings) == 128:
            return openings
    raise ValueError("符合条件的开局不足 128 个")


if __name__ == "__main__":
    openings = select()
    # 用正式棋规逐步验证。输出 fen 为对战起点，moves 从标准初始局面开始。
    cases = [dict(fen=START, moves=o["moves"]) for o in openings]
    replay_positions(cases)
    output = ROOT / "data/arena/openings.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(openings, indent=2) + "\n")
