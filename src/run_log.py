from datetime import datetime

import config as cfg


def log_summary(name: str, message: str):
    """按类别追加摘要，同时保留终端输出。"""
    directory = cfg.MODEL_DIR / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} phase={cfg.TRAINING_PHASE.get()} {message}"
    with (directory / f"{name}.log").open("a", encoding="utf-8") as file:
        print(line, file=file)
    print(line, flush=True)
