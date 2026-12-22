# chinese-chess

AlphaZero 风格的中国象棋 AI。

## 目录结构

- `engine/` 包含 Rust 棋规、MCTS、自对弈和 `chess_engine` Python 绑定。`engine/tools/` 下的 `eval/` 和 `replay/` 分别提供棋力评估和棋谱回放扩展。
- `train/` 包含 Python 模型、训练、推理和应用。
  - `training/`、`model/`、`data/`、`inference/` 负责训练流程、网络、样本处理和推理。
  - `evaluation/` 包含离线评估逻辑，入口为 `scripts/eval.py`。
  - [play/](train/play/README.md) 提供 FastAPI 网页对弈服务和前端。
  - `scripts/` 存放数据制作、模型导出和基准脚本，`tests/` 和 `typings/` 存放测试和类型声明。
  - 运行 `bash train/scripts/package_autodl.sh` 将代码、固定资源和监督学习数据打包到 `local/chess-autodl.tar`，会覆盖同名文件。
- `assets/` 存放固定开局、残局题库和 `pikafish/` 下的 Linux x86-64 引擎、NNUE 权重及许可证。
- `docs/` 存放算法、规则和工程文档。
- `data/` 存放本地数据集、训练产物和评估结果，`local/` 存放构建缓存和临时文件。两者都不入 Git。

训练默认值见 [train/config.py](train/config.py)，`just train --help` 和 `just eval --help` 列出命令行选项。

## 运行

```bash
just sync                                  # 安装依赖并构建 chess_engine 与 chess_replay
just test                                  # 运行 Rust 与 Python 全部测试
just train reinforcement                   # 纯自对弈训练
just validate data/supervised/validation.bin data/runs/reinforcement/snapshots/*.pt  # 离线计算验证集 loss
just eval arena candidate.pt baseline.pt --save  # 固定开局换色对战，统计第一份权重的得分率和相对 Elo
just eval puzzles data/runs/reinforcement/model.pt               # 512 题残局评估
just eval pikafish data/runs/reinforcement/model.pt --nodes 100 500 2000 10000  # 多档位 Pikafish 对弈
just play --model data/runs/reinforcement/model.pt  # 网页对弈，自动安装 play 依赖组
just export-onnx data/runs/reinforcement/model.pt  # 可选，导出 ONNX
```

在仓库根目录运行命令，需要 Rust、uv 和 just。`just train` 自动同步训练环境。`just eval` 单独安装 eval 依赖组。

## 离线评估

三种模式都关闭搜索噪声，温度为 0，推理组批超时为 1 ms。用 `--save` 保存逐局结果到 `data/evals/`，或用 `--output <路径>` 指定 JSON 文件。

- `arena` 默认取 128 个固定开局，双方各执红黑一次，共 256 局。默认每步模拟 128 次，256 个半回合后仍未结束则判和。胜得 1 分，和得 0.5 分。全胜或全负时相对 Elo 无有限估计值。
- `puzzles` 默认测 512 道残局，模型执红，每步模拟 512 次，Pikafish 每步搜索 10,000 节点。只有在题目步数限制内获胜才算解出。报告中的 `mean_solved_plies` 按双方总落子数计算。
- `pikafish` 默认每档 64 个开局、128 局。按 `--nodes` 顺序逐档对战，复用同一份模型。在节点数对数尺度上按得分率插值，估算 50% 得分对应的节点预算。超出范围时报告上下界，交点不唯一时不定级。比较不同权重时保持开局、模拟次数、Pikafish 版本及线程数一致。

## 对比网络棋力

网络放在 [train/model/](train/model/)，共享残差块和胜和负预测头。只改 `--arch` 即可切换网络。默认主干为 192 通道、15 块，推理批次 1024，输入和输出各 4 个槽位，组批超时 3 ms，并发局数默认为推理批次大小乘以输入槽位数（4096 局），快搜 160 次，高搜 600 次。

```bash
just train supervised --data data/supervised/train.bin --arch base
just train supervised --data data/supervised/train.bin --arch resnet
just train supervised --data data/supervised/train.bin --arch hybrid
just eval arena candidate.pt baseline.pt --save  # 固定开局换色对战，统计第一份权重的得分率和相对 Elo
just eval puzzles data/runs/supervised-base/snapshots/00001250.pt
just eval arena candidate.pt baseline.pt --save  # 固定开局换色对战，统计第一份权重的得分率和相对 Elo
just eval puzzles data/runs/supervised/snapshots/00001250.pt
just eval arena candidate.pt baseline.pt --save  # 固定开局换色对战，统计第一份权重的得分率和相对 Elo
just eval puzzles data/runs/supervised-hybrid/snapshots/00001250.pt
```

| 架构 | 主干 | 策略头 |
| --- | --- | --- |
| `base` | ResNet | 1×1 卷积降至 2 通道，BN、ReLU、展平后全连接输出 8100 个动作分数 |
| `resnet`（默认） | ResNet | 起终点缩放点积 |
| `hybrid` | ResNet 与自注意力混合 | 起终点缩放点积 |

各次训练可分别在首个快照生成后评测。用相同步数的残局成绩初筛，再用相同开局和节点数对战 Pikafish。指定 `--run-name` 时请为不同网络使用独立名称。

## 训练与日志

监督学习默认从 `data/supervised/train.bin` 读取一轮。按块打乱，每轮保留尾批。强化学习使用独立实验目录，可以通过 `--init-weights` 加载监督权重，重新初始化优化器与回放池。

```bash
just train supervised --epochs 2 --validation data/supervised/validation.bin
just train reinforcement --init-weights data/runs/supervised/model.pt --max-samples 12500000
```

强化学习默认保留最近 50 万条样本，累计 5 万条后开始采样。每条新增样本提供两次采样额度。通过 `--capacity`、`--min-size`、`--reuse-ratio` 调整。训练批量默认 512。学习率按训练进度在前 2% 线性预热，随后余弦衰减。

- 每 `MODEL_SYNC_INTERVAL`（默认 200 步）在内存中向自对弈推理线程同步最新权重。
- 每 `CHECKPOINT_INTERVAL`（默认 1,250 步）及退出 / Ctrl+C 时保存完整恢复状态 `checkpoint.pt`。
- 每次定期保存检查点和正常完成训练时保存权重快照，写入 `data/runs/<run_name>/snapshots/<step>.pt`（供 `just eval` 独立评测棋力）；若提供了 `--validation`，同时计算一次验证集 loss 与 Top-1 命中率，写入 `logs/validation.jsonl`。
- 可通过 `--init-weights <path>` 从已有 `model.pt` / `snapshots/*.pt` / `checkpoint.pt` 热启动新实验（续训存在 `checkpoint.pt` 时自动忽略）。
- 退出时保存最新权重 `model.pt`。
- 快照、模型和断点均保存 `config` 与 `model`。评测和导出直接读取网络配置，热启动和续训要求网络配置一致。

旧版 PyTorch 权重可用 `PYTHONPATH=train uv run train/scripts/migrate_weights.py data/runs` 检查。停止对应训练后，加 `--apply` 执行迁移，原文件保存在同目录的 `*.pt.bak`。也可指定单个文件。迁移保留已有断点字段，不转换旧回放协议或 TorchScript 文件。

所有结构化训练日志统一以 JSONL 格式写入 `data/runs/<run_name>/logs/`：
- `logs/loss.jsonl`：训练损失、学习率、采样进度、复用率与吞吐率。
- `logs/selfplay.jsonl`：自对弈对局数、真实平均步数、红黑胜率/和棋率及推理平均批次大小。
- `logs/validation.jsonl`：定期验证集 loss 与 Top-1 命中率。

## 训练接口

PyO3 接口、批次字段与样本二进制格式详见 [docs/pipeline-protocol.md](docs/pipeline-protocol.md)。
