"""单模型或双模型离线推理，每个模型独占一个端口。"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import torch

import config as cfg
import inference
from inference.buffer import InferInputBuffer, InferOutputBuffer
from inference.worker import InferenceWorker
from training.validation import load_model

PIKAFISH_EXECUTABLE = str(cfg.ASSETS_DIR / "pikafish/Pikafish-Linux-x86-64-universal")


def eval_player_config(simulations: int) -> dict:
    return asdict(cfg.MctsPlayerConfig(
        num_simulations=simulations, fast_simulations=simulations, full_search_prob=1.0,
        dirichlet_fraction=0.0, min_dirichlet_fraction=0.0, dirichlet_decay_moves=0,
        temperature=0.0, min_temperature=0.0, temperature_decay_moves=0,
    ))


def prepare_predictor(weights: Path) -> inference.Predictor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = load_model(weights, device)
    predictor = inference.Predictor(model, device, dtype)
    predictor.prepare()
    return predictor


def run_eval(predictor, cases, *, simulations, parallel_games, batch_size,
             move_limit_loss=False, pikafish_nodes=None, pikafish_threads=2,
             pikafish_executable=PIKAFISH_EXECUTABLE, opponent=None):
    from chess_eval import Eval

    if (opponent is None) == (pikafish_nodes is None):
        raise ValueError("choose either a model opponent or Pikafish nodes")
    if not cases or min(simulations, parallel_games, batch_size) < 1:
        raise ValueError("expected cases and positive search, concurrency and batch sizes")
    # 离线评估并发低于训练，沿用原有 1 ms 组批超时。
    infer = cfg.InferenceConfig(max_batch_size=batch_size, timeout_ms=1)
    config = {
        "num_parallel_games": min(parallel_games, len(cases)),
        "move_limit_loss": move_limit_loss,
        "player": eval_player_config(simulations),
        "inference": asdict(infer),
        "cases": cases,
    }
    if opponent is None:
        config["pikafish"] = {
            "executable": str(pikafish_executable), "threads": pikafish_threads,
            "hash_mb": 16, "nodes": pikafish_nodes, "queue_capacity": 128,
        }

    def buffers(model):
        pin = model.device.type == "cuda"
        return (InferInputBuffer(batch_size, infer.input_slots, pin_memory=pin),
                InferOutputBuffer(batch_size, infer.output_slots, pin_memory=pin))

    session = Eval(config, *buffers(predictor), buffers(opponent) if opponent is not None else None)
    try:
        first = InferenceWorker(predictor)
        if opponent is None:
            first.run(session)
        else:
            second = InferenceWorker(opponent)
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="arena") as pool:
                try:
                    jobs = [pool.submit(first.run, session), pool.submit(second.run, session.opponent())]
                    for job in as_completed(jobs):
                        job.result()
                except BaseException:
                    # 必须在等待线程池退出前唤醒阻塞在另一端口的消费者。
                    session.stop()
                    raise
        return session.result()
    finally:
        session.stop()
