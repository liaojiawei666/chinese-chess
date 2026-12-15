# Pipeline Protocol

Rust 自对弈通过两条 Unix socket 向 Python 发送评估请求和训练样本。Python 将收到的训练样本视图存入内存中的 ReplayBuffer。

---

## 1. 文件路径约定

```
local/
  models/
    model_gen_0001.pt         ← 推理读取 PyTorch 权重
    model_gen_0001.onnx       ← GUI 读取 ONNX 模型
    latest.json               ← training 每次导出后更新
  samples/
    shard_000000.bin          ← Python 样本接收进程写入
    shard_000001.bin
    archive/                  ← training 读完后移入
      shard_000000.bin
config.json                   ← 双方共享，只读
```

- 模型命名使用 `model_gen_{generation:04d}.pt` 和 `model_gen_{generation:04d}.onnx`。
- Shard 命名：`shard_{index:06d}.bin`

---

## 2. latest.json

training 每次导出新模型后**原子写入**（先写临时文件再 rename）。

```json
{
  "generation": 3,
  "model_path": "/path/to/local/models/model_gen_0003.onnx",
  "checkpoint_path": "model_gen_0003.pt"
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `generation` | int | 从 0 开始的模型版本号 |
| `model_path` | string | GUI 读取的 ONNX 模型路径 |
| `checkpoint_path` | string | 相对于 `latest.json` 所在目录的 PyTorch 权重路径 |

推理进程在每个批次前检查版本并加载最新权重。`just train` 启动时可等待训练端发布第一份 PyTorch 权重。

---

## 3. Shard 二进制格式

以下为磁盘 shard 格式。训练 socket 使用第 6 节的独立格式。

```
[Header]  8 bytes
  magic:            u32 = 0x32535843 ("CXS2")
  num_samples:      u32

[Sample × num_samples]  变长
  position:         Position  (§6)
  policy_count:     u16
  policy:           (action: u16, probability: f32) × policy_count
  value:            f32       (+1 胜 / -1 负 / 0 和，当前行棋方视角)
```

读入 batch 时，Python 解开历史走法并生成模型输入。策略损失在 `legal_moves` 指定的动作上归一化，未被访问的合法动作目标概率为零。

读取端也兼容旧的 `0x43585347` shard。旧样本保存棋子平面、未吃子计数、稀疏策略和胜负，使用全动作空间归一化。

---

## 4. ONNX 模型 I/O

| 方向 | 名称 | shape | dtype | 说明 |
|------|------|-------|-------|------|
| input | `state` | `[batch, 99, 10, 9]` | float32 | 编码规则见 `docs/encode.mdc` |
| output[0] | `policy` | `[batch, 8100]` | float32 | raw logits，softmax 由 MCTS 做 |
| output[1] | `value` | `[batch, 1]` | float32 | tanh 输出，[-1, 1] |

---

## 5. 清理机制

### 模型

训练端对新发布的 PyTorch 和 ONNX 文件按 **3 个版本**保留。

### Shard

training 将 shard 加载进 replay buffer 后，移入 `local/samples/archive/`。archive 目录仅用于事后分析，可定期手动清理。

---

## 6. Unix socket

Rust 监听 `/tmp/chess_inference.sock` 和 `/tmp/chess_training.sock`，Python 分别连接。每帧以小端 `u32` 记录正文长度，不含帧头自身的 4 字节。单帧正文最多 64 MiB。

| 连接 | 方向 | 消息体字段，按顺序排列 |
|------|------|------------------------|
| 推理 | Rust → Python | `B: u32`、`action_offsets: u32 × (B+1)`、`State × B`、`action_ids: u16 × A` |
| 推理 | Python → Rust | `values: f32 × B`、`probabilities: f32 × A` |
| 训练 | Rust → Python | 连续的 `TrainingSample`，无需应答 |

```
[TrainingSample]
  sample_size:      u16       整条样本字节数，包含自身的 2 字节
  position:         Position
  policy:           (action: u16, probability: f32) × N
  value:            f32       行棋方视角的终局结果

[State]
  board:            u8 × 90   ([y][x] 展平，黑方底线为 y = 0)
  side_to_move:     u8        (红 0，黑 1)
  no_capture_plies: u8
  recent_count:     u8
  recent_moves:     (action: u16, captured_piece_index: u8) × 6，最新在前，空位填零

[Position]
  state:            State
  legal_count:      u16
  legal_moves:      u16 × legal_count
```

自对弈在同一条推理连接上最多允许两批请求同时等待应答。Python 用两个独立缓冲区交替预取，严格按请求顺序返回结果。Rust 按相同顺序分发结果，分发完成后才释放该批额度。残局评估和 Arena 每条连接最多一批在途。

推理每批包含 B 个局面，State 固定为 111 字节。动作偏移从 0 开始，以动作个数计，最后一个偏移是总动作数 A。请求和回复按同一偏移表切分每个局面的动作和概率。

训练样本按小端序编码。读完 Position 后，距样本末尾的剩余字节数减去 value 的 4 字节，再除以 6 即为策略条目数 N。Python 按 sample_size 切分样本，缓存从 Position 到 value 的视图。

走法编号使用固定棋盘坐标，推理按收到的合法动作顺序返回概率。训练连接每批最多发送 4096 条样本，通道关闭时发送剩余样本。
