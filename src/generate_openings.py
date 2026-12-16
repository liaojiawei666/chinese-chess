"""用 Pikafish 为长训练预生成额外的独立开局。"""
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from chess_engine import replay_positions

import config as cfg
from arena_openings import exclusions, position, sample_key
from split_supervised import mirror, samples

START = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"


def candidates(seed):
    rng = random.Random(seed)
    engine = Path(cfg.PikafishPlayerConfig().executable).resolve()
    with subprocess.Popen([engine], cwd=engine.parent, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as process:
        def send(command):
            print(command, file=process.stdin, flush=True)

        def read(prefix):
            for line in process.stdout:
                if line.startswith(prefix):
                    return line.strip()
            raise RuntimeError("Pikafish 提前退出")

        def search(nodes):
            send("position startpos moves " + " ".join(moves))
            send(f"go nodes {nodes}")
            scores = {}
            for line in process.stdout:
                if line.startswith("bestmove"):
                    return scores
                if " score cp " in line and " pv " in line:
                    fields = line.split()
                    rank = int(fields[fields.index("multipv") + 1])
                    scores[rank] = (int(fields[fields.index("cp") + 1]), fields[fields.index("pv") + 1])
            raise RuntimeError("Pikafish 搜索中断")

        rows = []
        try:
            send("uci")
            read("uciok")
            for _ in range(80):
                send("ucinewgame")
                send("setoption name MultiPV value 5")
                moves = []
                for _ in range(rng.choice([12, 14, 16])):
                    scores = search(3000)
                    if 1 not in scores:
                        break
                    moves.append(rng.choice([m for v, m in scores.values() if v >= scores[1][0] - 35]))
                else:
                    send("setoption name MultiPV value 1")
                    send("ucinewgame")
                    scores = search(10000)
                    if 1 not in scores or abs(scores[1][0]) > 30:
                        continue
                    send("d")
                    fen = read("Fen: ")[5:]
                    if read("Checkers:") == "Checkers:":
                        rows.append(dict(fen=fen, moves=moves, score_cp=scores[1][0], source="pikafish"))
        finally:
            if process.poll() is None:
                send("quit")
    return rows


def prefix(row):
    cells = bytearray(position({"fen": START}))
    for move in row["moves"][:6]:
        src, dst = [(9 - int(y)) * 9 + ord(x) - ord("a") for x, y in (move[:2], move[2:])]
        cells[dst], cells[src] = cells[src], 0
    return min(bytes(cells), mirror(bytes(cells)))


def extend_queue(options, existing, count):
    seen = exclusions(existing)
    prefixes = set(map(prefix, existing))
    selected = []
    seed = 10000 + len(existing)
    with ThreadPoolExecutor(6) as pool:
        for _ in range(10 + count // 32):
            groups = pool.map(candidates, range(seed, seed + 6))
            seed += 6
            rows = [row for group in groups for row in group]
            wanted = {k for r in rows for k in (position(r), mirror(position(r)))}
            for path in (options.supervised, options.validation):
                if path:
                    for sample in samples(path):
                        key = sample_key(sample)
                        if key in wanted:
                            seen.update((key, mirror(key)))
            for row in rows:
                key = position(row)
                first = prefix(row)
                if key not in seen and first not in prefixes:
                    selected.append(row)
                    seen.update((key, mirror(key)))
                    prefixes.add(first)
            if len(selected) >= count:
                break
        else:
            raise RuntimeError("Pikafish 无法补足独立开局")
    random.Random(seed).shuffle(selected)
    selected = selected[:count]
    replay_positions([dict(fen=START, moves=r["moves"]) for r in selected])
    path = cfg.MODEL_DIR / "arena_extra.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else []
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(old + selected))
    temp.replace(path)
