import json
import os
import signal
import subprocess
from contextlib import contextmanager, suppress
from dataclasses import asdict, replace
from tempfile import TemporaryDirectory

import config as cfg


@contextmanager
def start_engine(config: cfg.SelfplayConfig | cfg.EvaluationConfig):
    """Rust 启动时读取一次 JSON，后续只通过 Unix Socket 交换批次。"""
    with TemporaryDirectory(prefix="chess-") as directory:
        sockets = replace(config.inference, socket=f"{directory}/{config.inference.socket}")
        config = replace(config, inference=sockets)
        if isinstance(config, cfg.SelfplayConfig):
            config.train_sample_socket = f"{directory}/{config.train_sample_socket}"

        cfg.LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_name = "selfplay.log" if isinstance(config, cfg.SelfplayConfig) else "evaluation_moves.log"
        with (cfg.LOG_DIR / log_name).open("a") as engine_log, subprocess.Popen(
            [cfg.ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            stderr=engine_log, start_new_session=True,
        ) as engine:
            assert engine.stdin and engine.stdout
            try:
                with engine.stdin:
                    json.dump(asdict(config), engine.stdin)
                if engine.stdout.readline() != "ready\n":
                    raise RuntimeError(f"Rust 启动失败，退出码 {engine.wait()}，详见 {engine_log.name}")
                yield config, engine
            finally:
                if engine.poll() is None:
                    # 评估中断时同时回收同一进程组内的 Pikafish。
                    with suppress(ProcessLookupError):
                        os.killpg(engine.pid, signal.SIGTERM)
                    try:
                        engine.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            os.killpg(engine.pid, signal.SIGKILL)
