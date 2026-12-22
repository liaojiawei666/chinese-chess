"""纯策略对战 Pikafish，每个开局双方换色。"""
import argparse
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from chess_engine import ChessGame

from .dataset import BOS, action, collate
from .model import MoveTransformer

ASSETS = Path(__file__).resolve().parents[1] / "assets"


class Pikafish:
    def __init__(self, stack):
        exe = ASSETS / "pikafish/Pikafish-Linux-x86-64-universal"
        self.proc = stack.enter_context(subprocess.Popen(
            [str(exe)], cwd=exe.parent, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ))
        self.send("uci")
        self.read("uciok")
        self.send("setoption name Threads value 1\nsetoption name Hash value 16")

    def send(self, command):
        print(command, file=self.proc.stdin, flush=True)

    def read(self, tag):
        for line in self.proc.stdout:
            if line.startswith(tag):
                return line.split()
        raise RuntimeError(f"Pikafish 在返回 {tag} 前退出")


class Match:
    def __init__(self, engine, opening, color, length):
        self.engine = engine
        self.color = color
        self.length = length
        self.game = ChessGame()
        self.moves = []
        self.history = []
        self.no_capture = 0
        engine.send("ucinewgame\nisready")
        engine.read("readyok")
        for move in opening:
            self.position()
            self.play(move)

    def play(self, move):
        captured = self.history[-1][0][action(move) % 90]
        self.no_capture = 0 if captured else self.no_capture + 1
        self.game.apply_move(move)
        self.moves.append(move)

    def position(self):
        ply = len(self.moves)
        state = self.game.state()
        self.legal = state["legal_moves"]
        if self.length and ply % self.length == 0:
            self.history.clear()
        previous = action(self.moves[-1]) if ply else BOS
        self.history.append((state["board"], ply % 2, previous, list(map(action, self.legal)), -100))

    def score(self):
        status = self.game.state()["status"]
        if status in ("draw", "ongoing"):
            return 0.5
        return float(status == self.color + "_win")


def hybrid_inputs(games, device):
    import config as cfg
    from data.position import state_to_features

    states = torch.zeros(len(games), cfg.STATE_CHANNELS, 90, dtype=torch.int8)
    for i, game in enumerate(games):
        boards = [row[0] for row in reversed(game.history[-cfg.HISTORY:])]
        states[i, :len(boards)] = torch.tensor(boards, dtype=torch.int8)
        states[i, -2] = -1 if game.game.side_to_move == "red" else 1
        states[i, -1] = min(game.no_capture, cfg.NO_CAPTURE_DRAW_MOVES)
    return state_to_features(states.view(len(games), -1, 10, 9), device, torch.float32)


def choose(model, games, device):
    if games[0].length is None:
        logits, _ = model(hybrid_inputs(games, device))
        mask = torch.zeros(len(games), 8100, dtype=torch.bool)
        for i, game in enumerate(games):
            mask[i, game.history[-1][3]] = True
        return logits.masked_fill(~mask.to(device), -torch.inf).argmax(-1).tolist()
    batch = collate([g.history for g in games])
    logits = model(*(x.to(device) for x in batch[:-1]))
    last = [len(g.history) - 1 for g in games]
    return logits[range(len(games)), last].argmax(-1).tolist()


@torch.inference_mode()
def play_batch(model, games, nodes, device):
    while True:
        network, fish = [], []
        for g in games:
            if len(g.moves) >= 400 or g.game.is_terminal():
                continue
            g.position()
            if g.game.side_to_move == g.color:
                network.append(g)
            else:
                g.engine.send(f"position startpos moves {' '.join(g.moves)}\ngo nodes {nodes}")
                fish.append(g)
        if not network and not fish:
            return [g.score() for g in games]
        if network:
            choices = choose(model, network, device)
            for g, choice in zip(network, choices):
                g.play(next(m for m in g.legal if action(m) == choice))
        for g in fish:
            g.play(g.engine.read("bestmove")[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--nodes", type=int, nargs="+", default=[128])
    parser.add_argument("--openings", type=int, default=240)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    book = (ASSETS / "opening/openings.txt").read_text().splitlines()
    if not 1 <= args.openings <= len(book) or min(args.parallel, *args.nodes) < 1:
        parser.error("开局数超出范围或并发数、节点数非正")
    torch.set_num_threads(1)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    if ckpt.get("config", {}).get("arch") == "hybrid":
        from config import ModelConfig
        from model import build_model

        model = build_model(ModelConfig(**ckpt["config"]))
        model.to(memory_format=torch.channels_last)
        length = None
    else:
        length = ckpt["length"]
        model = MoveTransformer(**ckpt.get("config", {"length": length}))
    model.load_state_dict(ckpt["model"])
    model.to(args.device).eval()
    print(args.weights, ckpt.get("config"), flush=True)
    cases = [(line.split(), color) for line in book[:args.openings] for color in ("red", "black")]
    with ExitStack() as stack:
        engines = [Pikafish(stack) for _ in range(min(args.parallel, len(cases)))]
        for nodes in args.nodes:
            start = time.monotonic()
            scores = []
            for i in range(0, len(cases), len(engines)):
                games = [Match(e, moves, color, length)
                         for e, (moves, color) in zip(engines, cases[i:i + len(engines)])]
                scores.extend(play_batch(model, games, nodes, args.device))
            print(f"nodes={nodes} games={len(scores)} W/D/L="
                  f"{scores.count(1)}/{scores.count(0.5)}/{scores.count(0)} "
                  f"score={sum(scores)/len(scores):.2%} time={time.monotonic()-start:.1f}s", flush=True)
        for e in engines:
            e.send("quit")


if __name__ == "__main__":
    main()
