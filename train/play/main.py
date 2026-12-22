"""本地网页对弈，使用 Rust 搜索和 PyTorch 权重。"""
import argparse
from pathlib import Path
from threading import Lock
from time import perf_counter

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

import config as cfg
from chess_engine import ChessGame, MctsPlayer
from inference import Predictor
from inference.buffer import InferInputBatch
from training.validation import load_model


class Position(BaseModel):
    moves: list[str] = Field(default_factory=list)


class Search(Position):
    simulations: int = Field(default=512, ge=0)


def make_evaluator(path: Path, device: torch.device):
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    predictor = Predictor(load_model(path, device), device, dtype)
    predictor.prepare()
    if device.type == "cuda":
        # FastAPI 在工作线程中推理，启动前等待模型副本就绪。
        predictor.prepared.synchronize()

    def evaluate(state, actions):
        batch = InferInputBatch(
            0,
            torch.from_numpy(state).view(1, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH),
            torch.tensor(actions, device=device, dtype=torch.int32),
            torch.tensor([len(actions)], device=device, dtype=torch.int32),
        )
        values, probs = predictor(batch)
        return values.item(), probs.tolist()

    return evaluate


def create_app(model: str, device: str, evaluate) -> FastAPI:
    app = FastAPI()
    search_lock = Lock()

    @app.get("/")
    def index():
        return FileResponse(Path(__file__).parent / "web/index.html")

    @app.get("/api/info")
    def info():
        return {"model": model, "device": device}

    @app.post("/api/state")
    def state(request: Position):
        try:
            return ChessGame(request.moves).state()
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.post("/api/ai_move")
    def ai_move(request: Search):
        simulations = min(8192, max(16, request.simulations))
        try:
            game = ChessGame(request.moves)
            with search_lock:
                player = MctsPlayer(evaluate, simulations)
                start = perf_counter()
                proven, edges = player.search(game)
                elapsed = perf_counter() - start
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return {
            "best_move": edges[0][0],
            "value": edges[0][2],
            "proven": proven,
            "candidates": [
                {"mv": mv, "visits": visits, "q": q}
                for mv, visits, q in edges[:8] if visits
            ],
            "elapsed_ms": round(elapsed * 1000, 1),
        }

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--threads", type=int, default=1, help="CPU 推理线程数，0 使用 PyTorch 默认值")
    args = parser.parse_args()
    if args.cuda and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请移除 --cuda")
    if args.threads < 0:
        parser.error("--threads 必须非负")
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.cuda else "cpu")
    app = create_app(args.model.name, str(device), make_evaluator(args.model, device))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
