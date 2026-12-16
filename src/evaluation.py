import copy
import json
import random
import time
from dataclasses import asdict
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime

import torch
from torch.utils.tensorboard import SummaryWriter
from network import PolicyValueNet

import config as cfg
import arena_openings
from checkpoint import atomic_save
import inference
from chess_engine import Evaluation
from run_log import log_summary


DIFFICULTIES = ("easy", "medium", "hard")


def evaluation_move_limit(answer_moves: int) -> int:
    limit = max(cfg.EVALUATION_BASE_LIMIT, answer_moves + cfg.EVALUATION_EXTRA_MOVES)
    return min(2 * answer_moves, limit)


def difficulty_ranges(total: int):
    per_group, remainder = divmod(total, len(DIFFICULTIES))
    start = 0
    for index, level in enumerate(DIFFICULTIES):
        end = start + per_group + (index < remainder)
        yield level, slice(start, end)
        start = end


def evaluation_config() -> cfg.EvaluationConfig:
    if cfg.EVALUATION_GAMES == 512:
        cases = json.loads(cfg.FIXED_EVALUATION_SET.read_text())
        if len(cases) != 512:
            raise ValueError("固定评估集应包含 512 道题")
        return cfg.EvaluationConfig([
            cfg.Endgame(case["fen"], "red", evaluation_move_limit(case["answer_moves"]))
            for case in cases
        ])

    # 其他规模的性能测试仍从完整题库分档抽样。
    with cfg.ENDGAMES.open() as file:
        cases = json.load(file)
    easy_limit, medium_limit = cfg.EVALUATION_DIFFICULTIES
    easy, medium, hard = [], [], []
    for case in cases:
        if case["winner"] != "red":
            continue
        max_moves = evaluation_move_limit(len(case["moves"]))
        endgame = cfg.Endgame(case["fen"], "red", max_moves=max_moves)
        if case["mateIn"] <= easy_limit:
            easy.append(endgame)
        elif case["mateIn"] <= medium_limit:
            medium.append(endgame)
        else:
            hard.append(endgame)

    rng = random.Random(cfg.EVALUATION_SEED)
    selected = []
    for group, (_, bounds) in zip(
        (easy, medium, hard), difficulty_ranges(cfg.EVALUATION_GAMES), strict=True
    ):
        selected.extend(rng.sample(group, bounds.stop - bounds.start))
    return cfg.EvaluationConfig(selected)


def evaluate(model, device, dtype, config: cfg.EvaluationConfig, previous=None) -> list[dict]:
    models = [model] if previous is None else [model, previous]
    modes = [m.training for m in models]
    session = Evaluation(asdict(config))
    try:
        predictors = [inference.Predictor(m.eval(), device, dtype, shared=True) for m in models]
        inference.serve(session, predictors)
        return session.result()
    finally:
        for m, training in zip(models, modes):
            m.train(training)
        session.stop()


def log_score(writer, step, name, results: list[int]):
    wins = results.count(1)
    draws = results.count(0)
    losses = results.count(-1)
    solve_rate = wins / len(results)
    log_summary(
        "evaluation",
        f"step={step} {name} wins={wins} draws={draws} losses={losses} "
        f"solve_rate={solve_rate:.2%}",
    )
    writer.add_scalar(f"{name}/wins", wins, step)
    writer.add_scalar(f"{name}/draws", draws, step)
    writer.add_scalar(f"{name}/losses", losses, step)
    writer.add_scalar(f"{name}/solve_rate", solve_rate, step)
    return dict(wins=wins, draws=draws, losses=losses, solve_rate=solve_rate)


def save_evaluation(report, directory_name="evaluations"):
    directory = cfg.MODEL_DIR / directory_name
    directory.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False, indent=2)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"step_{report['step']:08d}_{timestamp}.json"
    with path.open("x", encoding="utf-8") as file:
        file.write(data)
    log_summary("evaluation", f"evaluation_file={path}")


def run_puzzles(model, step, writer, device, dtype):
    """模型执红，只有红胜计为破局。"""
    start = time.monotonic()
    config = evaluation_config()
    results = evaluate(model, device, dtype, config)
    elapsed = time.monotonic() - start

    log_summary("evaluation", f"step={step} evaluation_seconds={elapsed:.2f}")
    writer.add_scalar("evaluation/seconds", elapsed, step)
    scores = [game["value"] for game in results]
    total = log_score(writer, step, "evaluation", scores)
    by_difficulty = {}
    # Rust 按输入顺序返回，所以每档结果与抽样时的连续区间对应。
    for level, bounds in difficulty_ranges(len(config.endgames)):
        group = scores[bounds]
        by_difficulty[level] = log_score(writer, step, f"evaluation/{level}", group)
        for game in results[bounds]:
            game["difficulty"] = level
    for index, (case, game) in enumerate(zip(config.endgames, results, strict=True), 1):
        game.update(game_id=index, fen=case.fen, max_moves=case.max_moves, model_side=case.winner)
        game["mcts_moves"] = game["moves"][0::2]  # 题库红先，模型执红
    save_evaluation({
        "step": step,
        "seconds": elapsed,
        "simulations": config.player.num_simulations,
        "total": total,
        "by_difficulty": by_difficulty,
        "games": results,
    })


def arena_config(openings=None):
    if openings is None:
        openings = arena_openings.fixed()
    # 复用解题对局的 winner 字段表示当前模型执哪一方。
    return cfg.ArenaConfig([
        cfg.Endgame(opening["fen"], side, cfg.ARENA_MAX_MOVES)
        for opening in openings for side in ("red", "black")
    ])


def arena_history(step):
    """只读取已完成的 Arena 轮次，跳过解题快照和恢复点以后的记录。"""
    for path in sorted((cfg.MODEL_DIR / "arena").glob("step_*.json"), reverse=True):
        if int(path.name.split("_")[1]) < step:
            report = json.loads(path.read_text())
            return report["step"], report.get("best_step", report["step"])
    return None, None


def run_arena(model, step, writer, device, dtype):
    previous, best = arena_history(step)
    if previous is None:
        atomic_save(model.state_dict(), cfg.MODEL_DIR / "best.pt")
        save_evaluation(dict(step=step, best_step=step, games=[]), "arena")
        writer.add_scalar("arena/best_step", step, step)
        log_summary("evaluation", f"step={step} arena 建立初始基准")
        return

    start = time.monotonic()
    openings = arena_openings.select(step)
    config = arena_config(openings)
    cases = config.endgames
    # 同一开局的红黑两局始终分配给同一对手。
    groups = [(previous, 0, len(cases))]
    if previous != best:
        half = len(cases) // 4 * 2
        groups = [(previous, 0, half), (best, half, len(cases))]
    opponent = copy.deepcopy(model).eval()
    games = []
    scores = {}
    for opponent_step, first, end in groups:
        opponent.load_state_dict(torch.load(snapshot_path(opponent_step),
                                            map_location="cpu", weights_only=True))
        config.endgames = cases[first:end]
        results = evaluate(model, device, dtype, config, opponent)
        for index, (game, case) in enumerate(zip(results, config.endgames, strict=True), first):
            game.update(opening_kind=openings[index // 2]["kind"],
                        opening_id=index // 2 + 1, fen=case.fen, model_side=case.winner,
                        opponent_step=opponent_step)
        games.extend(results)
        scores[opponent_step] = arena_stats(results)

    elapsed = time.monotonic() - start
    promoted = scores[best]["score"] >= cfg.ARENA_PROMOTION_SCORE
    best_step = step if promoted else best
    if promoted:
        atomic_save(model.state_dict(), cfg.MODEL_DIR / "best.pt")
    total = arena_stats(games)
    metrics = dict(**total, seconds=elapsed, previous_score=scores[previous]["score"],
                   best_score=scores[best]["score"], previous_step=previous,
                   opponent_best_step=best, best_step=best_step, promoted=int(promoted))
    by_kind = {kind: arena_stats([g for g in games if g["opening_kind"] == kind])
               for kind in ("fixed", "dynamic")}
    metrics.update({f"{k}_score": v["score"] for k, v in by_kind.items()})
    for name, value in metrics.items():
        writer.add_scalar(f"arena/{name}", value, step)
    log_summary("evaluation", f"step={step} arena previous={previous} "
                f"previous_score={metrics['previous_score']:.2%} best={best} "
                f"best_score={metrics['best_score']:.2%} promoted={promoted} seconds={elapsed:.2f}")
    save_evaluation(dict(step=step, previous_step=previous, opponent_best_step=best,
                         best_step=best_step, promoted=promoted, seconds=elapsed,
                         simulations=config.player.num_simulations, max_moves=cfg.ARENA_MAX_MOVES,
                         by_kind=by_kind, previous=scores[previous], best=scores[best], total=total, games=games), "arena")


def arena_stats(games):
    values = [game["value"] for game in games]
    wins, draws, losses = (values.count(v) for v in (1, 0, -1))
    return dict(wins=wins, draws=draws, losses=losses, score=(wins + 0.5 * draws) / len(values))


def snapshot_path(step):
    return cfg.MODEL_DIR / "snapshots" / f"{step:08d}.pt"


def evaluate_snapshot(options, phase, step, device, dtype):
    cfg.TRAINING_PHASE.set(phase)
    model = PolicyValueNet()
    model.load_state_dict(torch.load(snapshot_path(step), map_location="cpu", weights_only=True))
    model.to(device=device, memory_format=torch.channels_last).eval()
    with SummaryWriter(log_dir=str(cfg.LOG_DIR / "eval"), flush_secs=10) as writer:
        if options.validation is not None:
            from validate import validate
            metrics = validate(model, options.validation, device)
            for key, value in metrics.items():
                writer.add_scalar(f"validation/{key}", value, step)
            log_summary("validation", f"step={step} " + json.dumps(metrics))
        puzzles_due, arena_due = cfg.evaluation_due(step)
        if puzzles_due:
            run_puzzles(model, step, writer, device, dtype)
        if arena_due:
            run_arena(model, step, writer, device, dtype)


@contextmanager
def background_evaluation(options, device, dtype):
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="evaluation") as pool:
        def submit(model, step):
            atomic_save(model.state_dict(), snapshot_path(step))

            def report(future):
                try:
                    future.result()
                except Exception:
                    log_summary("evaluation", f"step={step} evaluation_failed\n{traceback.format_exc()}")

            job = pool.submit(evaluate_snapshot, options, cfg.TRAINING_PHASE.get(), step, device, dtype)
            job.add_done_callback(report)

        yield submit
