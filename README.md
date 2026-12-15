# chinese-chess

AlphaZero 风格的中国象棋 AI。

- `engine/` 包含规则、局面编码、MCTS 和 Rust 自对弈入口。
- `trainer/` 包含 PyTorch 网络、推理进程和训练循环。
- `play_gui/` 是读取 ONNX 模型的人机对战界面。
- `config.json` 配置训练和自对弈。模型、样本和日志默认写入 `local/`。

## 训练和评估数据

- `data/supervised/train.bin` 是本地监督训练文件，不提交到 Git。
- `local/supervised/` 保存原始棋谱、清洗后的棋谱和 Pikafish 标注，不提交到 Git。
- `data/endgame/` 保存残局题库。`endgames.eval512.json` 固定评估题目，`endgames.wins.json` 用于其他规模的评估抽样。规则测试同时使用 `endgames.wins.json` 和 `endgames.fail.json`。
- `data/arena/openings.json` 固定 128 个对战开局。直接载入 `fen` 即可开始对战，若需要历史则从标准初始局面重放 `moves`。每个开局交换红黑各下一局。使用原始监督数据和已编译的 release 引擎运行 `python3 scripts/select_openings.py` 可重新生成。
- `local/runs/<run_name>/` 保存训练产生的权重、检查点、日志和评估结果。

将私有监督训练压缩包 `oss://llm-data-1/chinese-chess/train.bin.gz` 下载到 `local/supervised/` 后，在仓库根目录解压（约需 2.4 GB 空间）。已有 `train.bin` 可跳过此步。

```bash
mkdir -p data/supervised
gzip -dc local/supervised/train.bin.gz > data/supervised/train.part && mv data/supervised/train.part data/supervised/train.bin
```

启动监督训练，读完文件后进入自对弈。

```bash
just train --supervised "$PWD/data/supervised/train.bin"
```

## Arena 对战评估

按全局训练步数，每 15,000 步解题，每 25,000 步进行 Arena 对战。任一评估到期时，将当前权重保存到 `local/runs/<run_name>/snapshots/<步数>.pt`。单独的评估进程按步数依次读取快照，仅执行到期的评估。每 75,000 步两项共用一份快照，先解题再对战。训练和自对弈继续运行。训练退出前会等待已提交的评估结束。没有历史快照时跳过对战。此后与同一实验中步数更小的最近一次快照对战，续训时沿用已有快照。

双方关闭探索噪声，每步各自搜索 128 次。128 个固定开局换色共 256 局，从开局 FEN 起最多再走 256 步，超限判和。当前模型得分率为（胜局数 + 0.5 × 和局数）÷ 总局数。TensorBoard 记录 `arena/score`，逐局结果保存到实验目录的 `arena/`。评估不产生训练样本，也不改变模型晋升或训练策略。

## 运行

```bash
just sync
just test
just train           # 启动训练进程、Python 推理进程和它管理的 Rust 自对弈
just selfplay        # 使用最新 PyTorch 权重独立生成样本
just trainer        # 消费已有样本继续训练
just play            # 人机对弈
```

Rust 通过推理 Unix socket 批量发送待评估局面和合法着法。Python 用 PyTorch 推理，返回合法着法的概率和局面估值。另一条 Unix socket 把整局训练样本交给 Python 样本接收进程，写成二进制 shard。训练端读取 shard 并发布新一代权重。协议见 [Pipeline Protocol](docs/pipeline-protocol.md)。

默认日志是 `local/logs/trainer.log` 和 `local/logs/selfplay.log`。后者记录模型加载和样本保存进度。测试或小规模运行可用 `just config=path/to/config.json train`，并在配置中指定独立的模型和样本目录。

## 模型

训练发布 `.pt` 权重供 Python 推理，也导出 `.onnx` 供 GUI。拥有 `.pt` 权重时，重启训练会加载网络权重并递增版本号，优化器重新初始化。

只有旧 ONNX 时，GUI 可继续加载它。运行 `just train` 会创建新一代 PyTorch 模型再开始自对弈。独立运行 `just selfplay` 需要已有 `.pt` 权重，新目录可用 `just export-model` 创建初始模型。若目录已有旧 ONNX，显式执行 `just export-model --force` 才会用随机初始化的网络发布新一代模型。

### 单卡训练与推理的资源分配

**优先保障自对弈推理，训练按样本到达速度运行。** 同一张 GPU 上先沿用两个进程共享显卡的方式，无需预先划分固定比例。

下表采用 RTX 3070 Ti 全流程实测 的配置，网络为 10 个残差块、128 通道，使用 BF16。

| 指标 | 训练 | 自对弈推理 |
|---|---:|---:|
| 实测 batch_size | 256 | 平均 96 |
| 工作期间吞吐量 | 5,325 样本/秒 | 19,711 局面/秒 |
| 全程平均处理量（含等待和评估） | 110 样本/秒 | 约 15,980 局面/秒 |
| 网络显存估算（含固定开销） | 301.64 MiB | 15.08 MiB |
| 每个新增样本的理论计算量 | 3.34 GFLOPs | 71.21 GFLOPs |
| 理论计算量占比 | 4.5% | 95.5% |

按每步 128 次模拟、每次模拟一次网络推理、每条样本训练 2 次估算。实际推理次数受终局、搜索树复用和未完对局影响。计算量占比不能直接当作 GPU 时间或显存配额。

本轮每秒生成约 57 条样本，按 2 倍复用率，训练每秒处理约 114 条即可跟上。建议先固定训练 batch 为 256，调整自对弈并发局数和推理 batch，以每秒生成的新样本数判断收益。

显存由 [estimate_network_cost](trainer/src/network.py) 估算，未计入 CUDA 上下文、算子工作区和缓存。部署时还需测量两个进程同时运行的显存峰值。
