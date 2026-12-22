from datetime import datetime
import json
from pathlib import Path
import time

import torch

import config as cfg
from selfplay import SelfplayStats


def log_metrics(log_dir: Path, name: str, record: dict, summary: str) -> None:
    """将结构化指标追加到 JSONL 日志文件，同时向终端输出简明摘要。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    entry = {"time": timestamp, **record}
    with (log_dir / f"{name}.jsonl").open("a", encoding="utf-8") as file:
        print(json.dumps(entry, ensure_ascii=False), file=file)
    print(f"{timestamp} [{name}] phase={record['phase']} {summary}", flush=True)


class TrainLogger:
    """累计窗口内损失并按周期输出 JSONL 与终端摘要。"""

    def __init__(self, options: cfg.RunConfig, data, selfplay, device: torch.device):
        self._options = options
        self._data = data
        self._selfplay = selfplay
        self._loss_totals = torch.zeros(2, device=device)
        self._steps = 0
        self._last_time = time.monotonic()
        self._last_received = data.received_samples
        self._last_selfplay = selfplay.stats() if selfplay else SelfplayStats()
        self._last_batches = 0
        self._last_positions = 0

    def record(self, policy_error: torch.Tensor, wdl_error: torch.Tensor) -> None:
        self._loss_totals += torch.stack((policy_error, wdl_error))
        self._steps += 1

    def flush(self, step: int, lr: float) -> None:
        policy_avg, wdl_avg = (self._loss_totals / self._steps).tolist()
        now = time.monotonic()
        elapsed = max(now - self._last_time, 1e-9)
        sp = self._selfplay.stats() if self._selfplay else SelfplayStats()
        received = self._data.received_samples
        progress = self._data.progress
        reuse_ratio = self._data.sampled_samples / max(received, 1)
        samples_per_sec = (received - self._last_received) / elapsed
        steps_per_sec = self._steps / elapsed
        total_loss = policy_avg + wdl_avg

        log_metrics(
            self._options.log_dir,
            "loss",
            {
                "phase": self._options.mode,
                "step": step,
                "session_games": sp.games,
                "received_samples": received,
                "progress": progress,
                "reuse_ratio": reuse_ratio,
                "samples_per_sec": samples_per_sec,
                "steps_per_sec": steps_per_sec,
                "lr": lr,
                "loss": total_loss,
                "policy_loss": policy_avg,
                "wdl_loss": wdl_avg,
            },
            f"step={step} session_games={sp.games} "
            f"samples={received} ({progress:.2%}) "
            f"reuse={reuse_ratio:.2f} sps={samples_per_sec:.1f} lr={lr:.6g} loss={total_loss:.4f} policy={policy_avg:.4f} wdl={wdl_avg:.4f}",
        )

        if sp.games > self._last_selfplay.games:
            prev = self._last_selfplay
            dg = sp.games - prev.games
            avg_moves = (sp.finished_moves - prev.finished_moves) / dg
            red_win = (sp.red_wins - prev.red_wins) / dg
            black_win = (sp.black_wins - prev.black_wins) / dg
            draw = (sp.draws - prev.draws) / dg

            total_batches, positions = sp.inference_batches, sp.inference_positions
            infer_batch = (
                (positions - self._last_positions) / (total_batches - self._last_batches)
                if total_batches > self._last_batches
                else 0.0
            )
            self._last_batches, self._last_positions = total_batches, positions
            self._last_selfplay = sp

            log_metrics(
                self._options.log_dir,
                "selfplay",
                {
                    "phase": self._options.mode,
                    "step": step,
                    "games": sp.games,
                    "delta_games": dg,
                    "avg_moves": avg_moves,
                    "red_win_rate": red_win,
                    "black_win_rate": black_win,
                    "draw_rate": draw,
                    "infer_batch": infer_batch,
                },
                f"step={step} games={sp.games} delta={dg} avg_moves={avg_moves:.1f} "
                f"red={red_win:.2%} black={black_win:.2%} draw={draw:.2%} infer_batch={infer_batch:.1f}",
            )

        self._last_received, self._last_time = received, now
        self._loss_totals.zero_()
        self._steps = 0
