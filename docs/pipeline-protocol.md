# 训练接口

在仓库根目录执行 `just sync`。uv 根据 `pyproject.toml` 调用 maturin，开启 `engine` 的 `python` feature，构建并安装 PyO3 模块 `chess_engine`。

## 训练入口

两个任务共享 `training.trainer.Trainer`，每次运行只创建一种加载器。

- `just train supervised --data data/supervised/train.bin --epochs 2` 按帧读取样本，每块约 16,384 条，块内随机打乱。每轮的尾批独立训练。学习率进度按已完成轮数和当轮消费的文件字节比例估算。
- `just train reinforcement --max-samples 12500000` 创建 `SelfplayEngine`。恢复权重后，首次拉取才启动模型副本和推理线程。`try_samples(max_samples)` 返回至多指定数量的独立样本或 `None`。加载器等待时可响应停止事件。

两个加载器均可迭代，产出 `TrainingBatch`。监督训练无需自对弈或回放池。强化训练每隔 `MODEL_SYNC_INTERVAL` 步将最新权重发送给推理线程。

## 自对弈推理批次

`SelfplayEngine` 构造 `chess_engine.Selfplay` 时传入独立的输入、输出缓冲池。Python 按推理配置分配两块连续 CPU 内存，每块按槽位切分。Rust 后台按请求到达顺序直接写入输入槽位，从首个请求开始计时，满批或超时后发布。`next_infer_input_batch()` 阻塞等待并返回有效长度的 Tensor 视图和 `batch_id`，返回 `None` 表示结束。

| 字段 | 类型和形状 | 含义 |
|---|---|---|
| states | int8 [N, 9, 10, 9] | 七帧棋盘、行棋方（红 -1，黑 +1）、未吃子步数 |
| legal_action_counts | int16 [N] | 各局面的合法动作数，总和为 M |
| legal_actions | int16 [M] | 按局面拼接的合法动作 |
| values | float32 [N] | 行棋方预期价值（胜率减负率） |
| legal_probs | float32 [M] | 与 legal_actions 同序，每个局面独立归一化 |

CUDA 路径分别用三条流上传、计算和回传。上传完成后调用 `release_input(batch_id)`。写入端通过 `acquire_output(batch_id)` 取得该批次的输出视图，回传完成后调用 `submit_output(batch_id)`。Rust 按批次编号分发结果，允许乱序完成。在途批次上限为两个缓冲池的容量之和。

每个输入槽位依次存储 states、legal_actions、legal_action_counts，每个输出槽位依次存储 values、legal_probs。各段按配置的最大批次大小预留，动作段每个局面最多预留 1424 项。输入和输出槽位数由 `inference.input_slots` 和 `inference.output_slots` 指定，默认各 4 个。Rust 为每批保留回复通道和各局面动作数，输入归还后仍可独立切分输出。

同一块存储只供一个引擎使用。归还或提交后禁止继续访问该槽位的视图。停止时关闭就绪和空闲槽位通道，取消游戏任务。异步拷贝结束前仍须保活底层内存。

## 经验回放与解码

`ReinforcementLoader` 持有一个 Python 环形回放池，按 FIFO 淘汰旧样本，每批无放回抽样。累计采样数至多为 `floor(received_samples * reuse_ratio)`。收满后结清剩余额度，末批可以小于训练批量。学习率进度按已采样数量占总额度的比例计算。

训练和验证共用 `TrainingBatch.from_samples`。Python 将无长度头的样本列表和镜像标记交给 `chess_engine.unpack_samples`，Rust 解码并执行镜像。验证禁用镜像。返回的 NumPy 数组通过 `torch.from_numpy` 转成共享存储的 CPU 张量。

- `states`：`int8 [N, 9, 10, 9]`
- `legal`：`bool [N, 8100]`
- `policy`：`float32 [N, 8100]`
- `values`：`int64 [N]`（胜=0，和=1，负=2）

## 样本文件与检查点

样本文件按帧存储：每帧以小端 `u32` 标注字节数，帧内连续存放多条样本；每条样本以小端 `u16` 标注含自身在内的总字节数，随后依次为 111 字节局面头、合法动作数与列表、稀疏策略目标 `(u16, f32)`、行棋方视角终局值 `f32`。

`model.pt`、`snapshots/<step:08d>.pt` 和 `checkpoint.pt` 都包含网络配置 `config` 和权重 `model`（PyTorch 的 `state_dict`）。`checkpoint.pt` 另存优化器状态、`global_step`、加载器状态 `data`。监督模式保存轮数、文件偏移和已打乱但未消费的样本。强化模式保存累计收样数、采样数和按时间排序的回放池。两种模式使用独立断点，跨任务只用 `--init-weights` 加载权重。
