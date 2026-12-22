from contextlib import contextmanager, nullcontext
import signal
from threading import Event, current_thread, main_thread

import torch
from torch import nn

import config as cfg
from data.supervised import SupervisedLoader
from data.reinforcement import ReinforcementLoader
from inference import Predictor
from model.weights import read_weights, restore_weights
from selfplay import SelfplayEngine
from .checkpoint import load_checkpoint, save_checkpoint, save_model, save_snapshot
from .metrics import TrainLogger, log_metrics
from .step import learning_rate, train_step
from .validation import validate


@contextmanager
def stop_on_interrupt(stopping: Event):
    """Ctrl+C 只请求停止，保证当前优化器更新完整执行。"""
    if current_thread() is not main_thread():
        yield
        return

    previous_handler = signal.signal(signal.SIGINT, lambda *_: stopping.set())
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def run_validation(
    model: nn.Module,
    options: cfg.RunConfig,
    phase: str,
    step: int,
    device: torch.device,
) -> dict:
    model.eval()
    try:
        metrics = validate(model, options.validation, device)
    finally:
        model.train()
    log_metrics(
        options.log_dir,
        "validation",
        {"phase": phase, "step": step, **metrics},
        f"step={step} loss={metrics['loss']:.4f} policy={metrics['policy_loss']:.4f} "
        f"wdl={metrics['wdl_loss']:.4f} top1={metrics['top1']:.2%}",
    )
    return metrics


class Trainer:
    def __init__(self, model, device, dtype, options: cfg.RunConfig):
        self.options = options
        self.device, self.dtype = device, dtype
        self.model = model.to(device=device, dtype=torch.float32, memory_format=torch.channels_last).train()
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
        self.stopping = Event()
        self.selfplay = None
        if options.supervised:
            self.loader = SupervisedLoader(options.supervised, options.train_batch_size, options.epochs)
        else:
            self.selfplay = SelfplayEngine(options.selfplay(), Predictor(model, device, dtype))
            self.loader = ReinforcementLoader(
                self.selfplay.try_samples, options.train_batch_size, options.max_samples,
                capacity=options.capacity, min_size=options.min_size, reuse_ratio=options.reuse_ratio,
                stopping=self.stopping,
            )

    def run(self):
        options = self.options
        if not (options.model_dir / "checkpoint.pt").exists() and options.init_weights:
            restore_weights(self.model, read_weights(options.init_weights))
        self.step = load_checkpoint(self.model, self.optimizer, self.loader, options.model_dir)
        if self.loader.finished:
            return
        logger = TrainLogger(options, self.loader, self.selfplay, self.device)
        with stop_on_interrupt(self.stopping), self.selfplay or nullcontext():
            for batch in self.loader:
                lr = learning_rate(self.loader.progress)
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                logger.record(*train_step(self.model, self.optimizer, batch, self.device, self.dtype))
                self.step += 1
                if self.step == 1 or self.loader.finished or self.step % cfg.LOG_INTERVAL == 0:
                    logger.flush(self.step, lr)
                if self.selfplay and self.step % cfg.MODEL_SYNC_INTERVAL == 0:
                    self.selfplay.update(self.model)
                if self.loader.finished or self.step % cfg.CHECKPOINT_INTERVAL == 0:
                    self.save()
                    save_snapshot(self.model, self.step, options.model_dir)
                    if options.validation and not self.stopping.is_set():
                        run_validation(self.model, options, options.mode, self.step, self.device)
                if self.stopping.is_set():
                    break
        if not self.loader.finished:
            self.save()
        save_model(self.model, options.model_dir)

    def save(self):
        save_checkpoint(self.model, self.optimizer, self.step, self.loader, self.options.model_dir)
