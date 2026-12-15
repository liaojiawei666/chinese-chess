"""按题库答案复盘，评估网络对红方标准走法的 Top-N 命中率。"""
import json
import subprocess
import time
from datetime import datetime

import numpy as np
import torch

import config as cfg
from network import PolicyValueNet
from position import action_id, decode_position, encode_state


@torch.inference_mode()
def predict(model, cases, device, batch_size=512):
    data = subprocess.check_output(
        [cfg.ENGINE, "--policy-positions"], input=json.dumps(cases).encode()
    )
    targets = [action_id(move) for case in cases for move in case["moves"][::2]]
    states = np.empty((batch_size, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH), np.int8)
    legal = np.empty((batch_size, cfg.ACTION_SIZE), bool)
    offset = 0
    ranks = []
    for start in range(0, len(targets), batch_size):
        batch = targets[start:start + batch_size]
        size = len(batch)
        for index, target in enumerate(batch):
            offset, _ = decode_position(data, offset, states[index], legal[index])
            if not legal[index, target]:
                raise ValueError(f"标准动作不在合法动作列表中，位置 {start + index}")
        features = encode_state(states[:size], device, torch.bfloat16)
        with torch.autocast(device.type, dtype=torch.bfloat16):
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
    return {"positions": len(ranks), **{
        f"top{k}": sum(rank <= k for rank in ranks) / len(ranks) for k in (1, 3, 5)
    }}


def main():
    checkpoint = torch.load(cfg.MODEL_DIR / "checkpoint.pt", map_location="cpu", weights_only=True)
    device = torch.device("cuda")
    model = PolicyValueNet()
    model.load_state_dict(checkpoint["model"])
    model.to(device, memory_format=torch.channels_last).eval()
    torch.cuda.synchronize()
    start = time.perf_counter()
    cases = [case for case in json.loads(cfg.ENDGAMES.read_text()) if case["winner"] == "red"]
    ranks = predict(model, cases, device)
    groups = {"easy": [], "medium": [], "hard": []}
    easy, medium = cfg.EVALUATION_DIFFICULTIES
    results = []
    offset = 0
    for case in cases:
        end = offset + len(case["moves"][::2])
        level = "easy" if case["mateIn"] <= easy else "medium" if case["mateIn"] <= medium else "hard"
        groups[level].extend(ranks[offset:end])
        results.append(dict(fen=case["fen"], difficulty=level, ranks=ranks[offset:end]))
        offset = end
    report = dict(step=checkpoint["global_step"], puzzles=len(cases), total=summarize(ranks),
                  first=summarize([game["ranks"][0] for game in results]),
                  by_difficulty={name: summarize(values) for name, values in groups.items()})
    report["seconds"] = time.perf_counter() - start
    print(json.dumps(report, indent=2))
    directory = cfg.MODEL_DIR / "policy_accuracy"
    directory.mkdir(exist_ok=True)
    path = directory / f"step_{report['step']:08d}_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    path.write_text(json.dumps(dict(report, games=results), ensure_ascii=False, indent=2))
    print(path)


if __name__ == "__main__":
    main()
