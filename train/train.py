from contextlib import contextmanager
from datetime import datetime
import json
import math
from pathlib import Path
import signal
from threading import Event, current_thread, main_thread
import time

import torch
from torch import nn
from torch.nn import functional as F

import config as cfg
from checkpoint import load_checkpoint, save_checkpoint, save_model, save_snapshot
from inference import Predictor
from position import state_to_features
from train_data import MixConfig, ReplayConfig, TrainData
from validate import validate


def log_summary(log_dir: Path, name: str, message: str, *, phase: str) -> None:
    """按类别追加摘要日志，同时输出到终端。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} phase={phase} {message}"
    with (log_dir / f"{name}.log").open("a", encoding="utf-8") as file:
        print(line, file=file)
    print(line, flush=True)


def policy_loss(logits, legal_actions, target_policies):
    """只在合法动作上归一化，目标为 MCTS 访问次数分布。"""
    # 软标签交叉熵会计算 0 × log(p)，这里用有限负值避免 0 × (-inf)。
    masked_logits = logits.float().masked_fill(~legal_actions, torch.finfo(torch.float32).min)
    return F.cross_entropy(masked_logits, target_policies)


def learning_rate(received_samples: int, max_samples: int = cfg.MAX_SAMPLES) -> float:
    """按累计收样进度线性预热，再余弦衰减到最低学习率。"""
    progress = min(received_samples / max_samples, 1.0)
    if progress < cfg.WARMUP_RATIO:
        ratio = progress / cfg.WARMUP_RATIO
    else:
        decay = (progress - cfg.WARMUP_RATIO) / (1.0 - cfg.WARMUP_RATIO)
        ratio = 0.5 * (1.0 + math.cos(math.pi * decay))
    return cfg.MIN_LEARNING_RATE + (cfg.LEARNING_RATE - cfg.MIN_LEARNING_RATE) * ratio


def train_step(model, optimizer, batch, device, dtype):
    states, legal_actions, target_policies, target_wdl = batch
    features = state_to_features(states, device, dtype)
    legal_mask = torch.from_numpy(legal_actions).to(device)
    policy_targets = torch.from_numpy(target_policies).to(device)
    wdl_targets = torch.from_numpy(target_wdl).to(device)
    return train_features(model, optimizer, features, legal_mask, policy_targets, wdl_targets)


def train_features(model, optimizer, features, legal_mask, policy_targets, wdl_targets):
    device, dtype = features.device, features.dtype
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        policy_logits, wdl_logits = model(features)

    policy_error = policy_loss(policy_logits, legal_mask, policy_targets)
    wdl_error = F.cross_entropy(wdl_logits.float(), wdl_targets)
    loss = policy_error + wdl_error

    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
    optimizer.step()
    return policy_error.detach(), wdl_error.detach()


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


class _TrainLogger:
    """累计窗口内损失并按周期输出文本日志。"""

    def __init__(self, options: cfg.RunConfig, data: TrainData, device: torch.device, phase: str):
        self._options = options
        self._data = data
        self.phase = phase
        self._loss_totals = torch.zeros(2, device=device)
        self._steps = 0
        self._last_time = time.monotonic()
        init_stats = data.stats()
        self._last_received = init_stats.received_samples
        self._last_supervised = init_stats.supervised_sampled
        self._last_selfplay = init_stats.selfplay
        self._last_batches = 0
        self._last_positions = 0

    def record(self, policy_error: torch.Tensor, wdl_error: torch.Tensor) -> None:
        self._loss_totals += torch.stack((policy_error, wdl_error))
        self._steps += 1

    def flush(self, step: int, lr: float) -> None:
        policy_avg, wdl_avg = (self._loss_totals / self._steps).tolist()
        now = time.monotonic()
        elapsed = max(now - self._last_time, 1e-9)
        stats = self._data.stats()
        if self.phase == "mixed" and stats.supervised_ratio == 0 and stats.selfplay_samples > 0:
            self.phase = "reinforcement"

        received = stats.received_samples
        supervised_ratio = (stats.supervised_sampled - self._last_supervised) / (
            self._steps * self._options.train_batch_size
        )
        reuse_ratio = stats.sampled_samples / max(received, 1)
        samples_per_sec = (received - self._last_received) / elapsed
        steps_per_sec = self._steps / elapsed

        log_summary(
            self._options.log_dir,
            "loss",
            f"step={step} session_games={stats.session_games} "
            f"samples={received}/{self._options.max_samples} "
            f"reuse={reuse_ratio:.3f} progress={received / self._options.max_samples:.2%} "
            f"selfplay={stats.selfplay_samples} target={stats.supervised_ratio:.2%} "
            f"supervised={supervised_ratio:.2%} "
            f"sps={samples_per_sec:.1f} steps_s={steps_per_sec:.1f} "
            f"lr={lr:.6g} loss={policy_avg + wdl_avg:.4f} "
            f"policy_loss={policy_avg:.4f} wdl_loss={wdl_avg:.4f}",
            phase=self.phase,
        )

        if self._data.needs_selfplay and stats.selfplay.games > self._last_selfplay.games:
            prev, sp = self._last_selfplay, stats.selfplay
            dg = sp.games - prev.games
            avg_moves = (sp.finished_moves - prev.finished_moves) / dg
            red_win = (sp.red_wins - prev.red_wins) / dg
            black_win = (sp.black_wins - prev.black_wins) / dg
            draw = (sp.draws - prev.draws) / dg

            total_batches, positions = stats.inference_batches, stats.inference_positions
            infer_batch = (
                (positions - self._last_positions) / (total_batches - self._last_batches)
                if total_batches > self._last_batches
                else 0.0
            )
            self._last_batches, self._last_positions = total_batches, positions
            self._last_selfplay = sp

            log_summary(
                self._options.log_dir,
                "selfplay",
                f"step={step} games={sp.games} delta_games={dg} "
                f"avg_moves={avg_moves:.1f} red_win={red_win:.2%} "
                f"black_win={black_win:.2%} draw={draw:.2%} "
                f"infer_batch={infer_batch:.1f}",
                phase=self.phase,
            )

        self._last_supervised = stats.supervised_sampled
        self._last_received, self._last_time = received, now
        self._loss_totals.zero_()
        self._steps = 0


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
    log_summary(options.log_dir, "validation", f"step={step} " + json.dumps(metrics), phase=phase)
    return metrics


def train(
    model: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
    options: cfg.RunConfig,
) -> None:
    # 参数和优化器状态保留 FP32，只有前向计算使用混合精度。
    model.to(device=device, dtype=torch.float32, memory_format=torch.channels_last).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    stopping = Event()
    predictor = Predictor(model, device, dtype)

    replay = ReplayConfig(
        capacity=cfg.REPLAY_BUFFER_CAPACITY,
        min_size=cfg.MIN_REPLAY_SIZE,
        batch_size=options.train_batch_size,
        reuse_ratio=cfg.REUSE_RATIO,
        mirror_probability=cfg.MIRROR_PROBABILITY,
        max_samples=options.max_samples,
    )
    data = TrainData(
        selfplay=options.selfplay(),
        predict=predictor,
        stopping=stopping,
        supervised=options.supervised,
        replay=replay,
        mix=MixConfig(
            options.initial_supervised_ratio,
            options.stable_supervised_ratio,
            options.mix_transition_samples,
        ),
    )
    global_step = load_checkpoint(model, optimizer, data, options.model_dir)
    if data.finished:
        return

    phase = "reinforcement"
    if options.supervised and (options.initial_supervised_ratio or options.stable_supervised_ratio):
        phase = "mixed" if data.needs_selfplay else "supervised"

    with stop_on_interrupt(stopping), data:
        logger = _TrainLogger(options, data, device, phase)
        for batch in data:
            lr = learning_rate(data.received_samples, options.max_samples)
            for group in optimizer.param_groups:
                group["lr"] = lr
            policy_error, wdl_error = train_step(model, optimizer, batch, device, dtype)
            global_step += 1
            logger.record(policy_error, wdl_error)

            if global_step == 1 or global_step % cfg.LOG_INTERVAL == 0:
                logger.flush(global_step, lr)

            if data.needs_selfplay and global_step % cfg.MODEL_SYNC_INTERVAL == 0:
                predictor.update(model)

            if global_step % cfg.CHECKPOINT_INTERVAL == 0:
                save_checkpoint(model, optimizer, global_step, data, options.model_dir)

            if global_step % options.snapshot_interval == 0:
                save_snapshot(model, global_step, options.model_dir)
                if options.validation is not None and not stopping.is_set():
                    run_validation(model, options, logger.phase, global_step, device)

    save_checkpoint(model, optimizer, global_step, data, options.model_dir)
    save_model(model, options.model_dir)
