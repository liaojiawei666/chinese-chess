"""自对弈会话，首次拉取样本时才复制模型并启动推理。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from chess_engine import Selfplay

from inference.buffer import InferInputBuffer, InferOutputBuffer
from inference.worker import InferenceWorker


@dataclass(frozen=True)
class SelfplayStats:
    games: int = 0
    moves: int = 0
    finished_moves: int = 0
    red_wins: int = 0
    black_wins: int = 0
    draws: int = 0
    inference_batches: int = 0
    inference_positions: int = 0


class SelfplayEngine:
    def __init__(self, config, predict):
        self._config = config
        self._predict = predict
        self._engine = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="selfplay")
        self._worker = None
        self._inference = InferenceWorker(predict)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._engine is not None:
                self._engine.stop()
        finally:
            self._pool.shutdown()
            if exc_type is None and self._worker is not None:
                self._worker.result()

    def start(self):
        if self._engine is not None:
            return
        predict = self._predict
        predict.prepare()
        pin = predict.device.type == "cuda"
        inference = self._config.inference
        self._engine = Selfplay(
            asdict(self._config),
            InferInputBuffer(inference.max_batch_size, inference.input_slots, pin_memory=pin),
            InferOutputBuffer(inference.max_batch_size, inference.output_slots, pin_memory=pin),
        )
        self._worker = self._pool.submit(self._inference.run, self._engine)

    def check(self):
        if self._worker is not None and self._worker.done():
            self._worker.result()
            raise RuntimeError("自对弈推理提前退出")

    def try_samples(self, max_samples: int) -> list[bytes] | None:
        self.start()
        self.check()
        assert self._engine is not None
        return self._engine.try_samples(max_samples)

    def update(self, model):
        if self._engine is not None:
            self.check()
            self._predict.update(model)

    def stats(self) -> SelfplayStats:
        stats = self._engine.stats() if self._engine is not None else {}
        return SelfplayStats(**stats, inference_batches=self._inference.batches, inference_positions=self._inference.positions)
