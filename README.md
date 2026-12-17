# chinese-chess

AlphaZero 风格的中国象棋 AI。

- `engine/`：纯 Rust 核心引擎（规则、局面编码、MCTS、自对弈、回放池、统计与 `chess_engine` PyO3 绑定）。
- `train/`：纯 PyTorch 训练（网络、异步单模型推理、混合采样、断点续训、验证集 loss 与权重快照）。
- `eval/`：独立离线棋力评估（自带 Rust `chess_eval` 扩展与 `eval/main.py` CLI，支持残局解难题及多档位 Pikafish 对弈）。
- `play/`：纯 Rust 网页人机对弈服务（ONNX Runtime），见 [play/README.md](play/README.md)。
- `scripts/`：数据制作/切分、ONNX 导出、离线策略分析与性能基准脚本。
- `assets/`：入库固定资源（`assets/endgame/` 残局题库与 `assets/openings/` 固定开局）。
- `data/`：本地数据集与运行产物（不入 Git：`data/supervised/`、`data/runs/`、`data/evals/`）。

训练默认值见 [train/config.py](train/config.py)，`just train --help` 和 `just eval --help` 列出命令行选项。

## 运行

```bash
just sync                                  # 安装依赖并构建 chess_engine 与 chess_eval
just test                                  # 运行 Rust 与 Python 全部测试
just train                                 # 纯自对弈训练
just validate data/supervised/val.bin data/runs/default/snapshots/*.pt  # 离线计算验证集 loss
just eval puzzles data/runs/default/snapshots/00002500.pt               # 512 题残局评估
just eval pikafish data/runs/default/snapshots/00002500.pt --nodes 100 500 2000 10000  # 多档位 Pikafish 对弈
just export-onnx data/runs/default/model.pt  # 导出 ONNX 供 play/ 使用
```

在仓库根目录运行命令，需要 Rust、uv 和 just。修改 Rust 源码后，`just train`、`just eval` 和 `just test` 会自动执行 `just sync`。

## 混合训练与日志

提供 `--supervised` 时同时运行监督读取与自对弈，按 `--initial-supervised-ratio` 线性过渡到 `--stable-supervised-ratio`（过渡周期由 `--mix-transition-samples` 指定）。两个比例均为 `1.0` 时为纯监督训练（不启动自对弈）；省略 `--supervised` 时为纯自对弈。

```bash
just train --run-name mixed-v1 \
  --supervised data/supervised/split-v1/train.bin \
  --validation data/supervised/split-v1/validation.bin
```

训练过程只负责训练本身：
- 每 `MODEL_SYNC_INTERVAL`（默认 200 步）在内存中向自对弈推理线程同步最新权重。
- 每 `CHECKPOINT_INTERVAL`（默认 1,250 步）及退出 / Ctrl+C 时保存完整恢复状态 `checkpoint.pt`。
- 每 `--snapshot-interval`（默认 2,500 步）保存一份模型权重快照到 `data/runs/<run_name>/snapshots/<step>.pt`（供 `just eval` 独立评测棋力）；若提供了 `--validation`，同时计算一次验证集 loss 与 Top-1 命中率，写入 `logs/validation.log`。
- 退出时保存最新权重 `model.pt`。

所有文本摘要日志统一写入 `data/runs/<run_name>/logs/`：
- `logs/loss.log`：训练损失、学习率、采样进度、监督占比与吞吐率。
- `logs/selfplay.log`：自对弈对局数、真实平均步数、红黑胜率/和棋率及推理平均批次大小。
- `logs/validation.log`：定期验证集 loss 与 Top-1 命中率。

## 训练接口

PyO3 接口、批次字段与样本二进制格式详见 [docs/pipeline-protocol.md](docs/pipeline-protocol.md)。
