import copy
import json
import random
import time
import multiprocessing
import signal
import traceback
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime

import torch
from torch.utils.tensorboard import SummaryWriter
from network import PolicyValueNet

import config as cfg
from checkpoint import atomic_save
import inference
from engine import start_engine
from run_log import log_summary
from unix_socket import UnixSocketClient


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
    with start_engine(config) as (runtime, engine):
        with UnixSocketClient(runtime.inference.socket) as client:
            was_training = model.training
            try:
                model.eval()
                if previous is None:
                    inference.serve(model, client, device, dtype, runtime.inference.batch_size)
                else:
                    with UnixSocketClient(runtime.inference.socket) as old_client:
                        inference.serve_arena((model, client), (previous, old_client),
                                              device, dtype, runtime.inference.batch_size)
            finally:
                model.train(was_training)
        assert engine.stdout
        result = engine.stdout.read()
        if engine.wait() != 0:
            raise RuntimeError("Rust 对局评估失败")
        return json.loads(result)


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


def arena_config():
    openings = json.loads(cfg.ARENA_OPENINGS.read_text())
    # 复用解题对局的 winner 字段表示当前模型执哪一方。
    return cfg.ArenaConfig([
        cfg.Endgame(opening["fen"], side, cfg.ARENA_MAX_MOVES)
        for opening in openings for side in ("red", "black")
    ])


def run_arena(model, step, writer, device, dtype):
    snapshots = cfg.MODEL_DIR / "snapshots"
    previous_step = max((int(p.stem) for p in snapshots.glob("*.pt")
                         if p.stem.isdigit() and int(p.stem) < step), default=None)
    if previous_step is None:
        log_summary("evaluation", f"step={step} arena 首次保存权重，跳过对战")
        return

    start = time.monotonic()
    config = arena_config()
    previous = copy.deepcopy(model).eval()
    previous.load_state_dict(torch.load(snapshots / f"{previous_step:08d}.pt",
                                        map_location="cpu", weights_only=True))
    results = evaluate(model, device, dtype, config, previous)
    elapsed = time.monotonic() - start
    for index, (game, case) in enumerate(zip(results, config.endgames, strict=True)):
        game.update(opening_id=index // 2 + 1, fen=case.fen, model_side=case.winner)
    values = [game["value"] for game in results]
    wins, draws, losses = (values.count(v) for v in (1, 0, -1))
    score = (wins + 0.5 * draws) / len(values)
    total = dict(wins=wins, draws=draws, losses=losses, score=score)
    log_summary("evaluation", f"step={step} arena previous_step={previous_step} "
                f"wins={wins} draws={draws} losses={losses} score={score:.2%} seconds={elapsed:.2f}")
    for name, value in total.items():
        writer.add_scalar(f"arena/{name}", value, step)
    writer.add_scalar("arena/seconds", elapsed, step)
    save_evaluation(dict(step=step, previous_step=previous_step, seconds=elapsed,
                         simulations=config.player.num_simulations, max_moves=cfg.ARENA_MAX_MOVES,
                         total=total, games=results), "arena")


def snapshot_path(step):
    return cfg.MODEL_DIR / "snapshots" / f"{step:08d}.pt"


def evaluate_snapshot(options, phase, step, device, dtype):
    """子进程只读取固定步数的快照，训练可以同时发布新版 model.pt。"""
    options.apply()
    cfg.TRAINING_PHASE = phase
    model = PolicyValueNet()
    model.load_state_dict(torch.load(snapshot_path(step), map_location="cpu", weights_only=True))
    model.to(device=device, memory_format=torch.channels_last).eval()
    with SummaryWriter(log_dir=str(cfg.LOG_DIR), filename_suffix=".eval") as writer:
        puzzles_due, arena_due = cfg.evaluation_due(step)
        if puzzles_due:
            run_puzzles(model, step, writer, device, dtype)
        if arena_due:
            run_arena(model, step, writer, device, dtype)


@contextmanager
def background_evaluation(options, device, dtype):
    # 仅传递配置和步数。单个 spawn 子进程依次处理所有快照，避免继承 CUDA 上下文。
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                             initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_IGN)) as pool:
        def submit(model, step):
            atomic_save(model.state_dict(), snapshot_path(step))

            def report(future):
                try:
                    future.result()
                except Exception:
                    log_summary("evaluation", f"step={step} evaluation_failed\n{traceback.format_exc()}")

            job = pool.submit(evaluate_snapshot, options, cfg.TRAINING_PHASE, step, device, dtype)
            job.add_done_callback(report)

        yield submit
