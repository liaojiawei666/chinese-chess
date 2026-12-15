import math
import signal
import time
from contextlib import closing, contextmanager
from threading import current_thread, main_thread

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torch.nn import functional as F

import config as cfg
from checkpoint import load_checkpoint, publish_model, save_checkpoint
from position import encode_state
from run_log import log_summary
from train_sample import ReplayBuffer, SampleSource, train_data_loader


def policy_loss(logits, legal_actions, target_policies):
    """只在合法动作上归一化，目标为 MCTS 访问次数分布。"""
    # 软标签交叉熵会计算 0 × log(p)，这里用有限负值避免 0 × (-inf)。
    masked_logits = logits.float().masked_fill(~legal_actions, torch.finfo(torch.float32).min)
    return F.cross_entropy(masked_logits, target_policies)


def learning_rate(received_samples: int) -> float:
    """按累计收样进度线性预热，再余弦衰减到最低学习率。"""
    progress = min(received_samples / cfg.MAX_SAMPLES, 1.0)
    if progress < cfg.WARMUP_RATIO:
        ratio = progress / cfg.WARMUP_RATIO
    else:
        decay = (progress - cfg.WARMUP_RATIO) / (1.0 - cfg.WARMUP_RATIO)
        ratio = 0.5 * (1.0 + math.cos(math.pi * decay))
    return cfg.MIN_LEARNING_RATE + (cfg.LEARNING_RATE - cfg.MIN_LEARNING_RATE) * ratio


def train_step(model, optimizer, batch, device, dtype):
    states, legal_actions, target_policies, target_wdl = batch
    features = encode_state(states, device, dtype)
    legal_mask = torch.from_numpy(legal_actions).to(device)
    policy_targets = torch.from_numpy(target_policies).to(device)
    wdl_targets = torch.from_numpy(target_wdl).to(device)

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
def stop_on_interrupt(replay: ReplayBuffer):
    """Ctrl+C 只请求停止，保证当前优化器更新完整执行。"""
    if current_thread() is not main_thread():
        yield
        return

    previous_handler = signal.signal(signal.SIGINT, lambda *_: replay.stop())
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def train(
    model: nn.Module, device: torch.device, dtype: torch.dtype,
    socket_path: str | SampleSource, evaluate=None, inference_totals=None,
) -> None:
    # 参数和优化器状态保留 FP32，只有前向计算使用混合精度。
    model.to(device=device, dtype=torch.float32, memory_format=torch.channels_last).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY
    )
    replay = ReplayBuffer(max_samples=cfg.MAX_SAMPLES)
    global_step = load_checkpoint(model, optimizer, replay)
    publish_model(model)
    if replay.should_stop:
        return

    if isinstance(socket_path, SampleSource):
        socket_path.skip = replay.received_samples
    loss_totals = torch.zeros(2, device=device)
    logged_steps = 0

    last_log = time.monotonic()
    last_received = replay.received_samples
    last_batches = last_positions = 0
    with (
        stop_on_interrupt(replay),
        SummaryWriter(log_dir=str(cfg.LOG_DIR)) as writer,
        closing(train_data_loader(socket_path, replay)) as batches,
    ):
        for batch in batches:
            lr = learning_rate(replay.received_samples)
            for group in optimizer.param_groups:
                group["lr"] = lr
            policy_error, wdl_error = train_step(model, optimizer, batch, device, dtype)
            global_step += 1
            loss_totals += torch.stack((policy_error, wdl_error))
            logged_steps += 1

            if global_step == 1 or global_step % cfg.LOG_INTERVAL == 0:
                policy_avg, wdl_avg = (loss_totals / logged_steps).tolist()
                now = time.monotonic()
                elapsed = now - last_log
                received = replay.received_samples
                metrics = {
                    "policy_loss": policy_avg,
                    "wdl_loss": wdl_avg,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "session_games": replay.session_games,
                    "received_samples": received,
                    "replay_size": len(replay),
                    "reuse_ratio": replay.sampled_samples / max(received, 1),
                    "samples_per_second": (received - last_received) / elapsed,
                    "steps_per_second": logged_steps / elapsed,
                }
                if inference_totals is not None:
                    total_batches, positions = inference_totals[:]
                    if total_batches > last_batches:
                        metrics["inference_batch_size"] = (
                            (positions - last_positions) / (total_batches - last_batches)
                        )
                    last_batches, last_positions = total_batches, positions
                for name, value in metrics.items():
                    writer.add_scalar(f"train/{name}", value, global_step)
                log_summary(
                    "loss",
                    f"step={global_step} session_games={replay.session_games} "
                    f"samples={received}/{cfg.MAX_SAMPLES} "
                    f"reuse={metrics['reuse_ratio']:.3f} progress={received / cfg.MAX_SAMPLES:.2%} "
                    f"lr={lr:.6g} loss={policy_avg + wdl_avg:.4f} "
                    f"policy_loss={policy_avg:.4f} wdl_loss={wdl_avg:.4f}",
                )
                last_received, last_log = received, now
                loss_totals.zero_()
                logged_steps = 0

            if global_step % cfg.MODEL_PUBLISH_INTERVAL == 0:
                publish_model(model)

            if global_step % cfg.CHECKPOINT_INTERVAL == 0:
                save_checkpoint(model, optimizer, global_step, replay)

            if evaluate and any(cfg.evaluation_due(global_step)) and not replay.should_stop:
                evaluate(model, global_step)
                if replay.should_stop:
                    break

    save_checkpoint(model, optimizer, global_step, replay)
    publish_model(model)
