"""按题库答案复盘，离线评估网络对红方标准走法的 Top-N 命中率。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import struct
import sys
import time

from chess_replay import replay_positions
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as cfg
from data.position import state_to_features
from training.validation import load_model

ENDGAMES = cfg.ASSETS_DIR / "endgame/endgames.wins.json"
DIFFICULTIES = (5, 10)
STATE = struct.Struct(f"<{cfg.SQUARES}sbBB" + "HB" * (cfg.HISTORY - 1))


def action_id(move: str) -> int:
    def square(file, rank):
        return (cfg.HEIGHT - 1 - int(rank)) * cfg.WIDTH + ord(file) - ord("a")

    return square(*move[:2]) * cfg.SQUARES + square(*move[2:])


def decode_position(data, offset, state, legal_actions):
    board_bytes, side_to_move, no_capture_plies, recent_move_count, *recent_moves = (
        STATE.unpack_from(data, offset)
    )
    piece_history = state[: cfg.HISTORY]
    piece_history[recent_move_count + 1 :].fill(0)
    piece_history[0].flat[:] = np.frombuffer(board_bytes, np.uint8)
    for step in range(recent_move_count):
        action, captured_piece = recent_moves[2 * step : 2 * step + 2]
        start, end = divmod(action, cfg.SQUARES)
        current = piece_history[step]
        previous = piece_history[step + 1]
        previous[:] = current
        previous.flat[start] = current.flat[end]
        previous.flat[end] = captured_piece
    if side_to_move not in (cfg.RED, cfg.BLACK):
        raise ValueError("invalid side to move")
    state[-2].fill(side_to_move)
    state[-1].fill(min(no_capture_plies, cfg.NO_CAPTURE_DRAW_MOVES))
    offset += STATE.size
    (legal_action_count,) = struct.unpack_from("<H", data, offset)
    offset += 2
    legal_action_ids = np.frombuffer(data, "<u2", legal_action_count, offset)
    offset += legal_action_count * 2
    legal_actions.fill(False)
    legal_actions[legal_action_ids] = True
    return offset, legal_action_ids


@torch.inference_mode()
def predict(model, cases, device, batch_size=512):
    data = replay_positions(cases)
    targets = [action_id(move) for case in cases for move in case["moves"][::2]]
    states = np.empty((batch_size, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH), np.int8)
    legal = np.empty((batch_size, cfg.ACTION_SIZE), bool)
    offset = 0
    ranks = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    for start in range(0, len(targets), batch_size):
        batch = targets[start : start + batch_size]
        size = len(batch)
        for index, target in enumerate(batch):
            offset, _ = decode_position(data, offset, states[index], legal[index])
            if not legal[index, target]:
                raise ValueError(f"标准动作不在合法动作列表中，位置 {start + index}")
        features = state_to_features(states[:size], device, dtype)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, _ = model(features)
        scores = logits.float().masked_fill(~torch.from_numpy(legal[:size]).to(device), -torch.inf)
        # 同分时按动作编号从小到大排列。
        order = scores.argsort(dim=1, descending=True, stable=True)
        matches = order == torch.tensor(batch, device=device)[:, None]
        ranks.extend((matches.int().argmax(dim=1) + 1).tolist())
    if offset != len(data):
        raise ValueError("复盘局面与标准答案数量不一致")
    return ranks


def summarize(ranks):
    return {
        "positions": len(ranks),
        **{f"top{k}": sum(rank <= k for rank in ranks) / len(ranks) for k in (1, 3, 5)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="权重或检查点路径（model.pt / snapshot / checkpoint.pt）")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    cases = [case for case in json.loads(ENDGAMES.read_text()) if case["winner"] == "red"]
    ranks = predict(model, cases, device)
    groups = {"easy": [], "medium": [], "hard": []}
    easy, medium = DIFFICULTIES
    results = []
    offset = 0
    for case in cases:
        end = offset + len(case["moves"][::2])
        level = "easy" if case["mateIn"] <= easy else "medium" if case["mateIn"] <= medium else "hard"
        groups[level].extend(ranks[offset:end])
        results.append(dict(fen=case["fen"], difficulty=level, ranks=ranks[offset:end]))
        offset = end
    report = dict(
        weights=str(args.weights),
        puzzles=len(cases),
        total=summarize(ranks),
        first=summarize([game["ranks"][0] for game in results]),
        by_difficulty={name: summarize(values) for name, values in groups.items()},
        seconds=time.perf_counter() - start,
    )
    print(json.dumps(report, indent=2))
    directory = args.weights.parent / "policy_accuracy"
    directory.mkdir(exist_ok=True)
    path = directory / f"{args.weights.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    path.write_text(json.dumps(dict(report, games=results), ensure_ascii=False, indent=2))
    print(path)


if __name__ == "__main__":
    main()
