# 网页人机对弈

在项目根目录执行以下命令，把模型路径换成已有的 PyTorch 权重。首次运行会通过 uv 安装 play 依赖组并构建 Rust 扩展。

```bash
just play --model data/runs/reinforcement/model.pt
```

打开 <http://127.0.0.1:8080>。默认使用 CPU 单线程，可用 `--threads 4` 调整。使用 NVIDIA GPU 时加 `--cuda`，首次搜索可能需要等待 PyTorch 编译。监听地址和端口可用 `--host`、`--port` 调整。服务没有身份验证，默认仅本机访问。

## 实现

FastAPI 提供网页和三个接口。每次请求都从初始局面重放完整走法，支持悔棋。AI 请求串行执行，共享同一个 PyTorch Predictor。

- `GET /api/info` 返回模型文件名和设备。
- `POST /api/state` 接收 `{"moves":["h2e2"]}`，返回棋盘、行棋方、终局状态和合法走法。
- `POST /api/ai_move` 接收 `{"moves":["h2e2"],"simulations":512}`，模拟次数限制在 16 到 8192，返回最佳走法、评分、证明结果、最多八个候选及耗时。

Python 的 `chess_engine.MctsPlayer` 每次搜索独立调用 Rust 的 `Mcts::search`，不复用上次搜索树。评估回调接收一维 int8 状态数组和合法动作编号列表，返回当前行棋方的价值和按原顺序排列的合法动作概率。搜索不改变传入的 `ChessGame`。
