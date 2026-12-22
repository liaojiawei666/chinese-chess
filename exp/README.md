# 小卒实战下一手预测

在原生支持 BF16 的 CUDA 设备上默认使用 BF16 混合精度训练。权重、AdamW 更新和验证保留 FP32。其他设备自动回退至 FP32，也可传入 `--fp32` 做对照。

在仓库根目录使用项目虚拟环境，额外安装 Parquet 依赖。以下命令运行一次短测。

```bash
uv pip install -r exp/requirements.txt
PYTHONPATH=train .venv/bin/python -m exp.train --device cuda --steps 10 --eval-batches 3
```

默认读取 `data/xiaozu/data/positions` 的 train 和 validation 分片。省略两个步数限制会顺序遍历训练集一轮并评估整个验证集。权重默认写入 `local/experiment/model.pt`，再次运行会覆盖同名文件。

保留重复局面以维持历史连续性。从初始局面逐步回放 played，在落子前生成棋盘和合法走法。若项目规则提前判终，跳过该局剩余记录。目标为实战着法，Top-k 衡量对实战的命中率。

默认每局按 32 个半回合切成不重叠窗口。首步输入 BOS，之后输入上一手。跨窗保留上一手，注意力上下文和绝对时间位置在新窗口重置。每个有效步都计算交叉熵，尾窗右侧补齐并忽略补位损失。

## 纯策略对战

```bash
PYTHONPATH=train .venv/bin/python -m exp.match local/experiment/model.pt --nodes 128 --openings 4
```

默认使用 240 个小卒开局，每个开局换色两局。可用 `--nodes 64 128 256` 连跑多档，`--parallel 8` 指定并发局数，每局一个单线程 Pikafish 进程。输出模型视角的胜、和、负和得分率，计时不含引擎启动。模型取合法走法最高分，不额外规避重复。使用项目棋规，含开局最多 400 个半回合，超限判和。

## 与 ResNet 128/10 接近的前向计算量

```bash
PYTHONPATH=train .venv/bin/python -m exp.train \
  --dim 192 --heads 6 --encoder-layers 6 --decoder-layers 2 \
  --steps 100 --eval-batches 5 --output local/experiment/d192-e6-d2.pt
```

默认配置为 128 维、4 头、4 层编码器、2 层解码器。新权重保存模型配置，对战时自动读取。以 32 步满窗摊到每个局面，192 维配置约 274M MAC，ResNet 128/10 含双头约 278M MAC。对战时会重新编码窗口内的历史棋盘。

## 三轮训练，限时 8 小时

```bash
PYTHONPATH=train .venv/bin/python -u -m exp.train --device cuda \
  --dim 256 --heads 4 --encoder-layers 10 --decoder-layers 3 \
  --epochs 3 --hours 8 --output local/experiment/d256-e10-d3/model.pt
```

每轮验证前保存权重。前两轮文件名为 `model-epoch1.pt` 和 `model-epoch2.pt`，最后一轮为 `model.pt`。时间预算包含验证。若训练中达到上限，完成当前批次后保存 `model-step步数.pt` 并退出。若验证中达到上限，保留该轮权重，跳过未完成的验证结果。权重文件不含优化器状态。

## 与 Hybrid 同条件对战

`exp` 可调用 `train` 和 `engine`，实验测试位于 `exp/tests`。从仓库根目录执行以下命令，使用 `PYTHONPATH=train` 加载训练模块。

```bash
PYTHONPATH=train .venv/bin/python -m exp.match data/runs/supervised-hybrid/snapshots/00023438.pt \
  --device cuda --nodes 128 1 8 2 4 --parallel 16
```

根据权重配置自动选择模型。Hybrid 使用当前及之前六个棋盘、行棋方和连续未吃子步数，只根据合法着策略分数选招。两个模型共用开局、棋规和计分程序。
