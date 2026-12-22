"""离线棋力评估：模型对战、残局解题、Pikafish 定级。"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as cfg
from evaluation.engine import prepare_predictor, run_eval
from evaluation.puzzles import difficulty_ranges, puzzle_move_limit
from evaluation.report import estimate_nodes, relative_elo, save_report, summarize_games

DEFAULT_PUZZLES = cfg.ASSETS_DIR / "endgame/endgames.eval512.json"
DEFAULT_OPENINGS = cfg.ASSETS_DIR / "opening/fixed.json"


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
    predictor = prepare_predictor(args.weights)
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
    solved = [len(game["moves"]) for game in results if game["value"] == 1]
    total["mean_solved_plies"] = sum(solved) / len(solved) if solved else None

    by_difficulty = {}
    if args.limit is None and len(cases) == 512:
        for level, bounds in difficulty_ranges(len(cases)):
            by_difficulty[level] = summarize_games(results[bounds])

    print(
        f"puzzles={total['games']} device={predictor.device} sim={args.simulations} nodes={args.nodes} "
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


def run_match(args, openings, predictor, *, nodes=None, opponent=None) -> dict:
    cases = [
        {"fen": opening["fen"], "model_side": side, "max_moves": args.max_moves}
        for opening in openings
        for side in ("red", "black")
    ]
    if opponent is None:
        label = f"nodes={nodes}"
        opponent_config = {"pikafish_nodes": nodes, "pikafish_threads": args.pikafish_threads}
    else:
        label = f"opponent={args.opponent}"
        opponent_config = {"opponent": opponent}
    print(
        f"{args.command} weights={args.weights} device={predictor.device} openings={len(openings)} "
        f"{label} games={len(cases)} sim={args.simulations} max_moves={args.max_moves}",
        flush=True,
    )
    start = time.monotonic()
    results = run_eval(
        predictor,
        cases,
        simulations=args.simulations,
        **opponent_config,
        parallel_games=args.parallel_games,
        batch_size=args.batch_size,
        move_limit_loss=False,
    )
    elapsed = time.monotonic() - start
    total = summarize_games(results)
    red_stats = summarize_games(results[0::2])
    black_stats = summarize_games(results[1::2])
    print(
        f"  games={total['games']} "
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
    return {
        **({"nodes": nodes} if nodes is not None else {}),
        "seconds": elapsed,
        "total": total,
        "red": red_stats,
        "black": black_stats,
        "games": results,
    }


def load_openings(args):
    openings = json.loads(args.book.read_text(encoding="utf-8"))[: args.openings]
    if not openings:
        raise ValueError("开局库为空")

    return openings


def cmd_arena(args):
    openings = load_openings(args)
    predictor = prepare_predictor(args.weights)
    opponent = prepare_predictor(args.opponent)
    match = run_match(args, openings, predictor, opponent=opponent)
    elo = relative_elo(match["total"]["score"])
    print(f"relative_elo={elo:+.1f}" if elo is not None else "relative_elo=unbounded")
    report = {
        "mode": "arena", "weights": str(args.weights), "opponent": str(args.opponent),
        "simulations": args.simulations, "max_moves": args.max_moves,
        "openings": len(openings), "relative_elo": elo, **match,
    }
    if args.save or args.output is not None:
        print(f"saved={save_report(report, args.output, 'arena')}")
    return report


def cmd_pikafish(args) -> dict:
    openings = load_openings(args)
    predictor = prepare_predictor(args.weights)
    tiers = [run_match(args, openings, predictor, nodes=n) for n in args.nodes]
    rating = estimate_nodes(tiers)
    if "estimate" in rating:
        print(f"等效节点数约 {rating['estimate']}")
    elif "above" in rating:
        print(f"所有档位得分均高于 50%，建议测试超过 {rating['above']} nodes 的档位")
    elif "below" in rating:
        print(f"所有档位得分均低于 50%，建议测试低于 {rating['below']} nodes 的档位")
    else:
        print("无法确定唯一的 50% 得分交点，建议增加开局样本或调整档位")
    report = {
        "mode": "pikafish",
        "weights": str(args.weights),
        "simulations": args.simulations,
        "max_moves": args.max_moves,
        "openings": len(openings),
        "tiers": tiers,
        "pikafish_threads": args.pikafish_threads,
        "equivalent_nodes": rating,
    }
    if args.save or args.output is not None:
        path = save_report(report, args.output, "pikafish")
        print(f"saved={path}", flush=True)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    puzzles = subparsers.add_parser("puzzles", help="残局解难题评估")
    pikafish = subparsers.add_parser("pikafish", help="与不同 nodes 档位的 Pikafish 对弈")
    arena = subparsers.add_parser("arena", help="两份模型权重交换红黑对战")
    for command in (puzzles, pikafish, arena):
        command.add_argument("weights", type=Path, help="被测模型权重")
        command.add_argument("--simulations", type=int, default=512 if command is puzzles else 128)
        command.add_argument("--parallel-games", type=int, default=512 if command is puzzles else 128)
        command.add_argument("--batch-size", type=int, default=512 if command is puzzles else 256)
        command.add_argument("--save", action="store_true", help="保存详细 JSON 报告到 data/evals/")
        command.add_argument("--output", type=Path, help="指定输出报告路径（隐含保存）")
    for command in (arena, pikafish):
        command.add_argument("--openings", type=int, default=128 if command is arena else 64,
                             help="开局数，每个开局交换红黑各下一局")
        command.add_argument("--book", type=Path, default=DEFAULT_OPENINGS)
        command.add_argument("--max-moves", type=int, default=256, help="单局最大半回合数，超限判和")
    for command in (puzzles, pikafish):
        command.add_argument("--pikafish-threads", type=int, default=2)

    arena.add_argument("opponent", type=Path, help="对手模型权重")
    puzzles.add_argument("--puzzles", type=Path, default=DEFAULT_PUZZLES)
    puzzles.add_argument("--nodes", type=int, default=10_000)
    puzzles.add_argument("--limit", type=int, help="只测前 N 道题")
    pikafish.add_argument("--nodes", nargs="+", type=int, default=[100, 500, 2000, 10000])

    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if type(value) is int and value < 1:
            parser.error(f"{name} must be positive")
    if args.command == "pikafish" and (min(args.nodes) < 1 or len(set(args.nodes)) != len(args.nodes)):
        parser.error("nodes must be positive and distinct")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.command == "puzzles":
        cmd_puzzles(args)
    elif args.command == "arena":
        cmd_arena(args)
    else:
        cmd_pikafish(args)


if __name__ == "__main__":
    main()
