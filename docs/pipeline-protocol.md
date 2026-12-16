# 训练接口

在仓库根目录执行 `just sync`。uv 根据 `pyproject.toml` 调用 maturin，开启 `engine` 的 `python` feature，安装 PyO3 模块 `chess_engine`。

## 训练入口

`train_data.TrainData` 将监督文件、自对弈和混合采样封装为一个迭代器。纯监督只传 `supervised` 路径，纯强化传 `selfplay` 配置和 `predict` 回调。两个来源一起使用时指定混合比例和过渡样本数。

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
step = load_checkpoint(model, optimizer, data)
with data:
    for batch in data:
        train_step(model, optimizer, batch, device, dtype)
        step += 1
        if step % cfg.MODEL_PUBLISH_INTERVAL == 0:
            predictor.update(model)
```

进入上下文后才按需复制已恢复的模型、启动自对弈和推理线程。退出时停止对弈并等待线程结束。训练时用 `data.stats()` 读取采样、对局和推理计数，学习率使用 `data.received_samples`。

## 推理与评估

Python 通过 `chess_engine.TrainData` 或 `chess_engine.Evaluation` 的 `next_inference_batch()` 读取请求，返回 `None` 时结束。推理服务按 `model_id` 选择回调，调用 `predict(states, action_offsets, action_ids)` 得到两个连续的 NumPy 数组，再调用一次 `batch.complete(values, probabilities)`。

自对弈时，`complete` 先检查数组长度，再复制结果并提交到容量为 1 的队列。返回后 Python 可以复用数组。独立的 Rust 线程将结果逐个发给 MCTS，与下一批推理并行。停止自对弈时会等待分发线程退出，之后提交的在途结果会被丢弃。Arena 和解题仍同步分发。

| 字段 | 类型和形状 | 含义 |
|---|---|---|
| model_id | 整数 | 0 为当前模型，1 为 Arena 对手 |
| states | int8 [N, 9, 10, 9] | 七帧棋盘、行棋方（红 -1，黑 +1）、未吃子步数 |
| action_offsets | uint32 [N+1] | 每个局面在动作数组中的起止偏移 |
| action_ids | uint16 [M] | 按局面拼接的合法动作 |
| values | float32 [N] | 行棋方胜率减负率 |
| probabilities | float32 [M] | 与 action_ids 同序，每个局面独立归一化 |

评估结束后调用一次 `session.result()`，按输入顺序取出对局结果。提前退出时调用 `session.stop()` 取消任务并等待 Rust 线程结束。解题仍由 Rust 启动外部 Pikafish。

## 经验回放

Rust 的 `TrainData` 管理两个独立的 `ReplayBuffer`。监督和自对弈各有一个按接收顺序淘汰的缓存，每池容量由 REPLAY_BUFFER_CAPACITY 指定。单批内分别无放回采样，再统一解码和随机镜像。

每次迭代从 `data` 取得四个 NumPy 数组，依次为 int8 局面、bool 合法动作掩码、float32 目标策略和 int64 胜和负类别。掩码和策略形状均为 [N, 8100]，胜、和、负分别对应 0、1、2。

迭代器等待新样本时会检查推理线程状态和停止请求。限时测试可以调用 `data.next_batch(timeout=0.1)`，超时或结束时返回 `None`，用 `data.finished` 判断采样额度是否已耗尽。

监督目标比例从初始值线性过渡到稳定值，进度为累计自对弈接收量除以 `mix_transition_samples`，上限为 1。每批目标监督数量四舍五入。自对弈缓存或复用额度不足时用监督数据补齐。监督文件太小、无法提供目标数量时可增加自对弈占比。

文件首轮读入的监督样本与新自对弈样本共同计入 `max_samples` 和学习率进度。文件读完后，能放入缓存的样本直接复用，更大的文件按监督采样消耗滚动重读。重读不产生额外训练额度，因此首轮额度用完后需要等待自对弈供样。

预热量取配置值、容量和样本上限中最小值，至少为一个批次。每次采样后，累计采样量不能超过累计接收量乘以复用率。达到接收上限后用完剩余的完整批次额度，再结束训练。

## 监督文件与检查点

局面中的行棋方按有符号单字节存储，红方为 -1，黑方为 1。展开棋盘状态和生成网络特征时保持该值。

监督文件逐帧存储，每帧以小端 u32 标注正文长度。正文是连续样本，每条以小端 u16 标注包含自身在内的总长度。样本依次存储局面、合法动作数量和列表、稀疏目标策略以及行棋方视角的终局值。编码见 `engine/src/selfplay.rs`，解码见 `engine/src/sample.rs`。

`data.snapshot()` 返回二进制数据，包含两池各自的接收和采样量、监督文件首轮计数和下一帧偏移、未消费的帧尾以及从旧到新的缓存样本。比例按当前参数与已恢复的自对弈计数计算。恢复时 `data.restore(state)` 直接定位文件偏移，缩小容量会保留最新样本。检查点不保存进行中的棋局或随机数生成器状态。
