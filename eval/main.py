"""离线棋力评估：残局解难题 & 多档位 Pikafish 对弈。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

from chess_eval import Eval
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))

import config as cfg
import inference
from validate import load_model

PIKAFISH_EXECUTABLE = str(cfg.ROOT / "pikafish/Pikafish-Linux-x86-64-universal")
DEFAULT_PUZZLES = cfg.ASSETS_DIR / "endgame/endgames.eval512.json"
DEFAULT_OPENINGS = cfg.ASSETS_DIR / "openings/fixed.json"
DIFFICULTIES = ("easy", "medium", "hard")


def puzzle_move_limit(answer_moves: int) -> int:
    return min(2 * answer_moves, max(60, answer_moves + 10))


def difficulty_ranges(total: int):
    per_group, remainder = divmod(total, len(DIFFICULTIES))
    start = 0
    for index, level in enumerate(DIFFICULTIES):
        end = start + per_group + (index < remainder)
        yield level, slice(start, end)
        start = end


def eval_player_config(simulations: int) -> dict:
    return {
        "num_simulations": simulations,
        "fast_simulations": simulations,
        "full_search_prob": 1.0,
        "c_puct": 1.5,
        "dirichlet_alpha": 0.15,
        "dirichlet_fraction": 0.0,
        "min_dirichlet_fraction": 0.0,
        "temperature": 0.0,
        "min_temperature": 0.0,
        "temperature_decay_moves": 0,
        "dirichlet_decay_moves": 0,
    }


def summarize_games(results: list[dict]) -> dict:
    total = len(results)
    values = [game["value"] for game in results]
    wins = values.count(1)
    draws = values.count(0)
    losses = values.count(-1)
    return {
        "games": total,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "solve_rate": wins / total if total else 0.0,
        "score": (wins + 0.5 * draws) / total if total else 0.0,
    }


def prepare_predictor(weights: Path) -> tuple[inference.Predictor, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = load_model(weights, device)
    predictor = inference.Predictor(model, device, dtype)
    predictor.prepare()
    return predictor, device


def run_eval(
    predictor: inference.Predictor,
    cases: list[dict],
    *,
    simulations: int,
    pikafish_nodes: int,
    parallel_games: int,
    batch_size: int,
    pikafish_threads: int,
    move_limit_loss: bool,
    pikafish_executable: str = PIKAFISH_EXECUTABLE,
) -> list[dict]:
    config = {
        "num_parallel_games": min(parallel_games, max(1, len(cases))),
        "move_limit_loss": move_limit_loss,
        "player": eval_player_config(simulations),
        "inference": {"batch_size": batch_size, "timeout_ms": 1},
        "pikafish": {
            "executable": pikafish_executable,
            "threads": pikafish_threads,
            "hash_mb": 16,
            "nodes": pikafish_nodes,
            "queue_capacity": 128,
        },
        "cases": cases,
    }
    session = Eval(config)
    try:
        inference.serve(session, predictor)
        return session.result()
    finally:
        session.stop()


def save_report(report: dict, output: Path | None, prefix: str) -> Path:
    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = cfg.EVALS_DIR / f"{prefix}_{timestamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(output)
    return output


def cmd_puzzles(args) -> dict:
    raw_cases = json.loads(args.puzzles.read_text(encoding="utf-8"))
    if args.limit is not None:
        raw_cases = raw_cases[: args.limit]
    if not raw_cases:
        raise ValueError("残局题目为空")

    cases = [
        {"fen": c["fen"], "model_side": "red", "max_moves": puzzle_move_limit(c["answer_moves"])}
        for c in raw_cases
    ]
    predictor, device = prepare_predictor(args.weights)
    start = time.monotonic()
    results = run_eval(
        predictor,
        cases,
        simulations=args.simulations,
        pikafish_nodes=args.nodes,
        parallel_games=args.parallel_games,
        batch_size=args.batch_size,
        pikafish_threads=args.pikafish_threads,
        move_limit_loss=True,
    )
    elapsed = time.monotonic() - start
    total = summarize_games(results)

    by_difficulty = {}
    if args.limit is None and len(cases) == 512:
        for level, bounds in difficulty_ranges(len(cases)):
            by_difficulty[level] = summarize_games(results[bounds])

    print(
        f"puzzles={total['games']} device={device} sim={args.simulations} nodes={args.nodes} "
        f"W/D/L={total['wins']}/{total['draws']}/{total['losses']} "
        f"solve_rate={total['solve_rate']:.2%} ({elapsed:.1f}s)",
        flush=True,
    )
    for level, stats in by_difficulty.items():
        print(
            f"  {level:6s}: {stats['wins']}/{stats['games']} solve_rate={stats['solve_rate']:.2%}",
            flush=True,
        )

    for index, (case, game) in enumerate(zip(cases, results, strict=True), 1):
        game.update(game_id=index, fen=case["fen"], max_moves=case["max_moves"], model_side="red")

    report = {
        "mode": "puzzles",
        "weights": str(args.weights),
        "simulations": args.simulations,
        "pikafish_nodes": args.nodes,
        "seconds": elapsed,
        "total": total,
        "by_difficulty": by_difficulty,
        "games": results,
    }
    if args.save or args.output is not None:
        path = save_report(report, args.output, "puzzles")
        print(f"saved={path}", flush=True)
    return report


def cmd_pikafish(args) -> dict:
    openings = json.loads(args.book.read_text(encoding="utf-8"))[: args.openings]
    if not openings:
        raise ValueError("开局库为空")

    cases = [
        {"fen": opening["fen"], "model_side": side, "max_moves": args.max_moves}
        for opening in openings
        for side in ("red", "black")
    ]
    predictor, device = prepare_predictor(args.weights)
    print(
        f"pikafish weights={args.weights} device={device} openings={len(openings)} "
        f"games_per_tier={len(cases)} sim={args.simulations} max_moves={args.max_moves}",
        flush=True,
    )

    tiers = []
    for nodes in args.nodes:
        start = time.monotonic()
        results = run_eval(
            predictor,
            cases,
            simulations=args.simulations,
            pikafish_nodes=nodes,
            parallel_games=args.parallel_games,
            batch_size=args.batch_size,
            pikafish_threads=args.pikafish_threads,
            move_limit_loss=False,
        )
        elapsed = time.monotonic() - start
        total = summarize_games(results)
        red_stats = summarize_games(results[0::2])
        black_stats = summarize_games(results[1::2])
        print(
            f"  nodes={nodes:<6d} games={total['games']} "
            f"W/D/L={total['wins']}/{total['draws']}/{total['losses']} "
            f"score={total['score']:.2%} red={red_stats['score']:.2%} "
            f"black={black_stats['score']:.2%} ({elapsed:.1f}s)",
            flush=True,
        )
        for index, (case, game) in enumerate(zip(cases, results, strict=True)):
            game.update(
                opening_id=index // 2 + 1,
                fen=case["fen"],
                model_side=case["model_side"],
            )
        tiers.append({
            "nodes": nodes,
            "seconds": elapsed,
            "total": total,
            "red": red_stats,
            "black": black_stats,
            "games": results,
        })

    report = {
        "mode": "pikafish",
        "weights": str(args.weights),
        "simulations": args.simulations,
        "max_moves": args.max_moves,
        "openings": len(openings),
        "tiers": tiers,
    }
    if args.save or args.output is not None:
        path = save_report(report, args.output, "pikafish")
        print(f"saved={path}", flush=True)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    puzzles = subparsers.add_parser("puzzles", help="残局解难题评估")
    puzzles.add_argument("weights", type=Path, help="模型权重（snapshots/*.pt / model.pt / checkpoint.pt）")
    puzzles.add_argument("--puzzles", type=Path, default=DEFAULT_PUZZLES, help="残局题库 JSON 路径")
    puzzles.add_argument("--simulations", type=int, default=512, help="模型每步 MCTS 模拟次数")
    puzzles.add_argument("--nodes", type=int, default=10_000, help="Pikafish 搜索节点数")
    puzzles.add_argument("--parallel-games", type=int, default=512, help="并发对局数")
    puzzles.add_argument("--batch-size", type=int, default=512, help="推理最大批次大小")
    puzzles.add_argument("--pikafish-threads", type=int, default=2, help="Pikafish 线程数")
    puzzles.add_argument("--limit", type=int, help="只测前 N 道题")
    puzzles.add_argument("--save", action="store_true", help="保存详细 JSON 报告到 data/evals/")
    puzzles.add_argument("--output", type=Path, help="指定输出报告路径（隐含保存）")

    pikafish = subparsers.add_parser("pikafish", help="与不同 nodes 档位的 Pikafish 对弈")
    pikafish.add_argument("weights", type=Path, help="模型权重（snapshots/*.pt / model.pt / checkpoint.pt）")
    pikafish.add_argument("--nodes", nargs="+", type=int, default=[100, 500, 2000, 10000], help="Pikafish 节点档位列表")
    pikafish.add_argument("--openings", type=int, default=64, help="使用开局数（每局红黑各下 1 局）")
    pikafish.add_argument("--book", type=Path, default=DEFAULT_OPENINGS, help="固定开局库 JSON 路径")
    pikafish.add_argument("--simulations", type=int, default=128, help="模型每步 MCTS 模拟次数")
    pikafish.add_argument("--max-moves", type=int, default=256, help="单局最大半回合数，超限判和")
    pikafish.add_argument("--parallel-games", type=int, default=128, help="并发对局数")
    pikafish.add_argument("--batch-size", type=int, default=256, help="推理最大批次大小")
    pikafish.add_argument("--pikafish-threads", type=int, default=2, help="Pikafish 线程数")
    pikafish.add_argument("--save", action="store_true", help="保存详细 JSON 报告到 data/evals/")
    pikafish.add_argument("--output", type=Path, help="指定输出报告路径（隐含保存）")

    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.command == "puzzles":
        cmd_puzzles(args)
    else:
        cmd_pikafish(args)


if __name__ == "__main__":
    main()
