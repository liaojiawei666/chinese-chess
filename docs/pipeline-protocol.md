# 训练接口

在仓库根目录执行 `just sync`。uv 根据 `pyproject.toml` 调用 maturin，开启 `engine` 的 `python` feature，构建并安装 PyO3 模块 `chess_engine`。

## 训练入口

`train_data.TrainData` 将监督文件、自对弈和混合采样封装为一个迭代器。纯监督只传 `supervised` 路径，纯自对弈传 `selfplay` 配置和 `predict` 回调；两者同时使用时传入 `mix`（初始比例、稳定比例、过渡自对弈样本数）。

```python
from inference import Predictor
from train_data import MixConfig, TrainData

predictor = Predictor(model, device, dtype)
data = TrainData(
    supervised=options.supervised,
    selfplay=options.selfplay(),
    predict=predictor,
    mix=MixConfig(1.0, 0.25, 500_000),
)
step = load_checkpoint(model, optimizer, data, options.model_dir)
with data:
    for batch in data:
        train_step(model, optimizer, batch, device, dtype)
        step += 1
        if data.needs_selfplay and step % cfg.MODEL_SYNC_INTERVAL == 0:
            predictor.update(model)
```

进入上下文后才复制已恢复的模型并启动自对弈引擎与推理线程；退出时停止对弈并等待线程结束。训练时通过 `data.stats()` 读取采样、对局与推理计数，学习率使用 `data.received_samples`。

## 自对弈推理批次

Python 推理线程通过 `chess_engine.Selfplay.next_inference_batch()` 读取批次，返回 `None` 时结束；推理完成后调用一次 `batch.complete(values, probabilities)`。CUDA 下 `inference.serve` 使用双流 + pinned memory 异步流水线隐藏拷贝开销。

| 字段 | 类型和形状 | 含义 |
|---|---|---|
| states | int8 [N, 9, 10, 9] | 七帧棋盘、行棋方（红 -1，黑 +1）、未吃子步数 |
| action_offsets | uint32 [N+1] | 每个局面在动作数组中的起止偏移 |
| action_ids | uint16 [M] | 按局面拼接的合法动作 |
| values | float32 [N] | 行棋方预期价值（胜率减负率） |
| probabilities | float32 [M] | 与 action_ids 同序，每个局面独立归一化 |

Rust 侧 `BatchResponder` 允许最多两个在途批次乱序完成，Python 调用 `complete` 后结果立即回传给对应 MCTS 协程。

## 经验回放

`TrainData` 持有两个 Rust `chess_engine.ReplayBuffer`（自对弈池与监督池），各按 FIFO 淘汰旧样本。每次采样通过 `ReplayBuffer.sample_mixed` 分别无放回抽样、统一解码并按概率做左右镜像，返回四个 NumPy 数组：
- `states`：`int8 [N, 9, 10, 9]`
- `legal`：`bool [N, 8100]`
- `policy`：`float32 [N, 8100]`
- `values`：`int64 [N]`（胜=0，和=1，负=2）

监督比例随累计自对弈样本数从 `initial` 线性过渡到 `stable`。当 `stable == 0` 且完成过渡后，自动切换为纯自对弈采样。

## 样本文件与检查点

样本文件按帧存储：每帧以小端 `u32` 标注字节数，帧内连续存放多条样本；每条样本以小端 `u16` 标注含自身在内的总字节数，随后依次为 113 字节局面头、合法动作数与列表、稀疏策略目标 `(u16, f32)`、行棋方视角终局值 `f32`。

`checkpoint.pt` 保存模型权重、优化器状态、`global_step` 及两池序列化数据与监督文件偏移；`snapshots/<step:08d>.pt` 与 `model.pt` 仅保存模型 `state_dict`。
