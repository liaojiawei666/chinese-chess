# chinese-chess

AlphaZero 风格的中国象棋 AI。

- `engine/` 包含规则、局面编码、MCTS、自对弈和经验回放。
- `src/` 包含 PyTorch 网络、推理、训练和评估调度。
- `src/config.py` 定义训练默认值，`just train --help` 列出命令行选项。

## 训练和评估数据

- `data/supervised/train.bin` 是本地监督训练文件，不提交到 Git。
- `local/supervised/` 保存原始棋谱、清洗后的棋谱和 Pikafish 标注，不提交到 Git。
- `data/endgame/` 保存残局题库。`endgames.eval512.json` 固定评估题目，`endgames.wins.json` 用于其他规模的评估抽样。规则测试同时使用 `endgames.wins.json` 和 `endgames.fail.json`。
- `data/arena/fixed.json` 和 `queue.json` 分别保存 Pikafish 生成的 128 个固定开局及 1024 个已打乱的动态开局。`openings.json` 仅供历史实验复现。
- `local/runs/<run_name>/` 保存训练产生的权重、检查点、日志和评估结果。

将私有监督训练压缩包 `oss://llm-data-1/chinese-chess/train.bin.gz` 下载到 `local/supervised/` 后，在仓库根目录解压（约需 2.4 GB 空间）。已有 `train.bin` 可跳过此步。

```bash
mkdir -p data/supervised
gzip -dc local/supervised/train.bin.gz > data/supervised/train.part && mv data/supervised/train.part data/supervised/train.bin
```

## 混合训练

提供监督文件时，从训练开始就同时运行自对弈。下面的示例按默认比例混合两种样本。

```bash
just train --run-name mixed-v1 --supervised data/supervised/train.bin \
  --initial-supervised-ratio 1.0 --stable-supervised-ratio 0.25 \
  --mix-transition-samples 500000
```

默认累计接收 1 亿条样本。监督文件只在首轮计入累计收样数，重复读取和回放复用不增加进度。混合训练分三个阶段。

- 最初 50 万条自对弈样本期间，监督目标从 100% 线性降到 25%，之后保持到累计收样 3000 万。
- 累计收样 3000 万到 5000 万期间，监督目标线性降到 0。4000 万时为 12.5%，每批 256 条中目标有 32 条监督样本。
- 累计收样 5000 万到 1 亿期间，只用自对弈样本。供样不足时等待，不再用监督样本补齐。

自定义混入比例也会在累计 3000 万到 5000 万期间按相同进度衰减。两个比例都设为 1 时只读一轮监督文件，不启动自对弈。省略 `--supervised` 时只使用自对弈。TensorBoard 中的 `train/target_supervised_ratio` 是当前目标，`train/supervised_ratio` 是日志区间实际占比。

续训请沿用原实验名、监督文件和比例参数。默认恢复完整回放。首次续训可加 `--reset-replay`，跳过旧回放池的样本，保留模型、优化器、全局步数、累计计数和监督文件读取位置，重新积累样本。后续恢复时去掉该参数，避免再次清空。仍需包含回放计数的完整 `checkpoint.pt`。

```bash
just train --run-name main128x10-v1 --supervised data/supervised/split-v1/train.bin --reset-replay
```

默认学习率在前 3000 万条样本沿用原 5000 万预算的预热和余弦曲线，之后延长剩余余弦段，到 1 亿条样本时降至 0.0001。

## Arena 对战评估

按全局训练步数，每 15,000 步解题，每 25,000 步进行 Arena 对战。任一评估到期时，将当前权重保存到 `local/runs/<run_name>/snapshots/<步数>.pt`。后台评估线程按步数依次读取快照，仅执行到期的评估。每 75,000 步两项共用一份快照，先解题再对战。训练和自对弈继续运行。训练退出前会等待已提交的评估结束。

首次 Arena 将当前快照设为初始最佳模型。后续每轮分别与上轮 Arena 模型和历史最佳模型对战，各使用 32 个固定开局和 32 个动态开局，每个开局换色两局。两位对手相同时合并为 128 个开局。每轮共 256 局，双方每步搜索 128 次，关闭探索噪声，最多 256 步，超限判和。

固定开局分两组轮换。动态队列按 Arena 轮次顺序取出 64 个，重试同一步时复用同一组。默认容量覆盖 16 轮对战。开训时根据训练预算预先补足所需开局，额外开局保存到实验目录的 `arena_extra.json`，续训时请保留。补充开局使用 Pikafish MultiPV 生成 12、14 或 16 着，按 10000 节点评分筛选绝对值不超过 30 cp 的局面，并与提供的监督文件、验证文件排重。

切分监督文件时跳过包含保留开局的整局棋谱。训练时按棋盘和行棋方排除保留开局及其左右镜像，覆盖监督池、自对弈池和恢复的回放样本。历史模型已经学习过的局面无法撤回。

得分率为（胜局数 + 0.5 × 和局数）除以总局数。对历史最佳模型得分率达到 55% 时更新 `best.pt`。训练保持当前权重继续进行。逐局记录保存在实验目录的 `arena/`，续训时通过该目录和 `snapshots/` 恢复对手。

## AutoDL TensorBoard

在 AutoDL 上启动训练时，如果用户主目录下有 `autodl-tmp` 或 `tf-logs`，程序自动将事件写入 `~/tf-logs/<实验名>/`。在 AutoPanel 打开 [TensorBoard](https://www.autodl.com/docs/tensorboard/) 即可查看。也可以显式指定事件根目录。

```bash
just train --run-name mixed-v1 --tensorboard-dir /root/tf-logs \
  --supervised data/supervised/split-v1/train.bin \
  --validation data/supervised/split-v1/validation.bin
```

本地默认事件目录是 `local/runs/<实验名>/logs/`。训练与后台评估分别写入实验事件目录及其 `eval/` 子目录，每 10 秒刷新一次。模型、检查点和文本日志始终保留在 `local/runs/<实验名>/`。

| 曲线 | 说明 |
|---|---|
| `train/policy_loss`、`train/wdl_loss`、`train/learning_rate` | 训练损失和学习率 |
| `train/target_supervised_ratio`、`train/supervised_ratio` | 目标和实际监督占比 |
| `validation/top1`、`validation/wdl_loss` | 提供验证集后在评估快照上计算 |
| `evaluation/solve_rate` | 残局解题率 |
| `arena/previous_score`、`arena/best_score` | 对上轮和对本轮开始前最佳模型的得分率 |
| `arena/fixed_score`、`arena/dynamic_score` | 固定和动态开局各自的得分率 |
| `arena/best_step`、`arena/promoted` | 本轮结束后的最佳步数和晋升标记 |

## 运行

```bash
just sync           # 安装依赖，通过 maturin 构建 chess_engine
just test           # Rust 和 Python 测试
just train          # 从自对弈开始训练
just tensorboard    # 查看训练和评估指标
```

在仓库根目录运行命令。需要 Rust、uv 和 just。修改 Rust 源码后，`just train` 和 `just test` 会自动执行 `just sync`。直接调用 `.venv/bin/python` 前请先同步一次。

训练主线程从 Rust 回放缓存拉取批次。自对弈推理线程通过 PyO3 接收局面，按合法动作顺序返回概率和估值。解题和 Arena 复用同一推理循环。详见[训练接口](docs/pipeline-protocol.md)。

## 模型与恢复

`local/runs/<run_name>/checkpoint.pt` 保存模型、优化器、全局步数和 Rust 回放状态。使用相同的实验名、网络配置和监督文件重启即可续训。旧 Python 回放格式无法直接恢复，请用新的 `--run-name` 开始实验。Ctrl+C 会请求训练在本步完成后保存检查点并退出。

`model.pt` 只包含模型权重。自对弈使用独立的模型副本，训练线程定期发布内存快照，推理线程在批次之间加载最新权重。

### 单卡训练与推理的资源分配

下表记录重构前 RTX 3070 Ti 双进程实测数据，网络为 10 个残差块、128 通道，使用 BF16。当前版本见 [PyO3 单进程 GPU 基准](docs/performance.md#pyo3-单进程-gpu-基准)。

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

显存由 [estimate_network_cost](src/network.py) 估算，未计入 CUDA 上下文、算子工作区和缓存。部署时还需测量训练、推理和评估并行时的显存峰值。
