from datetime import datetime
import json
import math
from pathlib import Path

import config as cfg


def summarize_games(results: list[dict]) -> dict:
    total = len(results)
    values = [game["value"] for game in results]
    wins = values.count(1)
    draws = values.count(0)
    losses = values.count(-1)
    return {
        "games": total,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "solve_rate": wins / total if total else 0.0,
        "score": (wins + 0.5 * draws) / total if total else 0.0,
    }


def save_report(report: dict, output: Path | None, prefix: str) -> Path:
    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = cfg.EVALS_DIR / f"{prefix}_{timestamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(output)
    return output


def relative_elo(score):
    return 400 * math.log10(score / (1 - score)) if 0 < score < 1 else None


def estimate_nodes(tiers):
    """在 log(nodes) 上寻找唯一的 50% 交点，避免外推或多交点误判。"""
    points = sorted((t["nodes"], t["total"]["score"]) for t in tiers)
    if all(score > 0.5 for _, score in points):
        return {"above": points[-1][0]}
    if all(score < 0.5 for _, score in points):
        return {"below": points[0][0]}
    sides = [(score > 0.5) - (score < 0.5) for _, score in points]
    if sides != sorted(sides, reverse=True) or sides.count(0) > 1:
        return {"ambiguous": True}
    if 0 in sides:
        return {"estimate": points[sides.index(0)][0]}
    for (lo, a), (hi, b) in zip(points, points[1:]):
        if a > 0.5 > b:
            return {"estimate": round(lo * (hi / lo) ** ((a - 0.5) / (a - b)))}
    raise ValueError("invalid nodes sweep")
