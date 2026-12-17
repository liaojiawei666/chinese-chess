import argparse
from dataclasses import dataclass, field
from pathlib import Path

# 棋盘与局面编码
WIDTH, HEIGHT = 9, 10
SQUARES = WIDTH * HEIGHT
HISTORY = 7
PIECE_TYPES = 7
RED, BLACK = -1, 1
NO_CAPTURE_DRAW_MOVES = 120
STATE_CHANNELS = HISTORY + 2  # 棋盘历史、行棋方、连续未吃子步数

# 网络输入与输出
INPUT_CHANNELS = 2 * HISTORY * PIECE_TYPES + 2
ACTION_SIZE = SQUARES * SQUARES

# ResNet 主干默认值
HIDDEN_CHANNELS = 128
RESIDUAL_BLOCKS = 10

# 策略头与胜和负预测头
POLICY_CHANNELS = 64  # 每个起点、终点的特征维度
VALUE_CHANNELS = 16   # WDL 头的卷积输出通道数
VALUE_HIDDEN_SIZE = 128

# 经验回放
REPLAY_BUFFER_CAPACITY = 500_000  # 最多保留的样本数
MIN_REPLAY_SIZE = 50_000          # 开始训练前积累的样本数
REUSE_RATIO = 2.0                 # 每个新增样本允许的平均采样次数

# 训练默认值
TRAIN_BATCH_SIZE = 256
MIRROR_PROBABILITY = 0.5
LEARNING_RATE = 0.0005
MIN_LEARNING_RATE = 0.00003
WARMUP_RATIO = 0.02  # 按累计接收样本数线性预热
WEIGHT_DECAY = 0.0001
GRAD_CLIP_NORM = 1.0
MODEL_SYNC_INTERVAL = 200   # 每隔多少个训练步向自对弈推理线程同步内存权重
CHECKPOINT_INTERVAL = 1_250 # 每隔多少个训练步保存完整训练状态
SNAPSHOT_INTERVAL = 2_500   # 每隔多少个训练步保存权重快照并计算验证集损失
LOG_INTERVAL = 100          # 每隔多少个训练步输出平均损失
MAX_SAMPLES = 25_000_000    # 监督学习和自对弈累计接收的样本总上限

# 路径常量
ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"
DATA_DIR = ROOT / "data"
RUNS_DIR = DATA_DIR / "runs"
EVALS_DIR = DATA_DIR / "evals"


@dataclass
class MctsPlayerConfig:
    num_simulations: int = 600
    fast_simulations: int = 160
    full_search_prob: float = 0.25
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.15
    dirichlet_fraction: float = 0.25
    min_dirichlet_fraction: float = 0.0
    temperature: float = 1.0
    min_temperature: float = 0.0
    # 双方每次落子各计一步，两个周期独立做余弦衰减。
    temperature_decay_moves: int = 30
    dirichlet_decay_moves: int = 50


@dataclass
class InferenceConfig:
    batch_size: int = 1024
    timeout_ms: int = 2  # 等待组批的时间，不限制模型推理时间


@dataclass
class SelfplayConfig:
    num_parallel_games: int = 2048
    game_queue_capacity: int = 32
    train_sample_batch_size: int = 4096
    player: MctsPlayerConfig = field(default_factory=MctsPlayerConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


@dataclass
class RunConfig:
    run_name: str = "default"
    runs_dir: Path = RUNS_DIR
    supervised: Path | None = None
    validation: Path | None = None
    initial_supervised_ratio: float = 1.0
    stable_supervised_ratio: float = 0.25
    mix_transition_samples: int = 500_000
    blocks: int = RESIDUAL_BLOCKS
    channels: int = HIDDEN_CHANNELS
    simulations: int = MctsPlayerConfig.num_simulations
    fast_simulations: int = MctsPlayerConfig.fast_simulations
    full_search_prob: float = MctsPlayerConfig.full_search_prob
    max_samples: int = MAX_SAMPLES
    parallel_games: int = SelfplayConfig.num_parallel_games
    train_batch_size: int = TRAIN_BATCH_SIZE
    infer_batch_size: int = InferenceConfig.batch_size
    snapshot_interval: int = SNAPSHOT_INTERVAL

    @property
    def model_dir(self) -> Path:
        return self.runs_dir / self.run_name

    @property
    def log_dir(self) -> Path:
        return self.model_dir / "logs"

    def selfplay(self) -> SelfplayConfig:
        return SelfplayConfig(
            num_parallel_games=self.parallel_games,
            player=MctsPlayerConfig(
                num_simulations=self.simulations,
                fast_simulations=self.fast_simulations,
                full_search_prob=self.full_search_prob,
            ),
            inference=InferenceConfig(batch_size=self.infer_batch_size),
        )


def parse_args(args=None) -> RunConfig:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--run-name", help="实验目录名，同名恢复训练。监督模式默认 supervised，其余默认 default")
    parser.add_argument("--supervised", type=Path, help="混合训练使用的监督样本文件")
    parser.add_argument("--validation", type=Path, help="每次保存快照时计算固定验证集损失")
    for stage, label in (("initial", "初始"), ("stable", "稳定期")):
        parser.add_argument(
            f"--{stage}-supervised-ratio",
            type=float,
            default=argparse.SUPPRESS,
            help=f"{label}监督样本比例，范围 0 到 1，默认 {getattr(RunConfig, stage + '_supervised_ratio')}",
        )
    options = {
        "mix_transition_samples": "线性过渡到稳定比例所需的自对弈样本数",
        "blocks": "残差块数",
        "channels": "主干通道数",
        "simulations": "自对弈每步模拟次数",
        "max_samples": "累计接收样本上限",
        "parallel_games": "自对弈并发局数",
        "train_batch_size": "训练批次大小",
        "infer_batch_size": "自对弈推理最大批次大小",
        "snapshot_interval": "保存权重快照及验证集评估的训练步数间隔",
    }
    parser.add_argument(
        "--fast-simulations",
        type=int,
        default=RunConfig.fast_simulations,
        help="Playout Cap Randomization 快搜步模拟次数，范围 [1, --simulations]",
    )
    parser.add_argument(
        "--full-search-prob",
        type=float,
        default=RunConfig.full_search_prob,
        help="Playout Cap Randomization 高搜步采样概率，范围 (0, 1]",
    )
    for name, help_text in options.items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=int,
            default=getattr(RunConfig, name),
            help=help_text,
        )
    parsed = vars(parser.parse_args(args))
    if not parsed["supervised"]:
        for key in ("initial_supervised_ratio", "stable_supervised_ratio"):
            if parsed.setdefault(key, 0.0) != 0:
                parser.error("配置监督混入比例需要 --supervised")
    run = RunConfig(**parsed)
    for ratio in (run.initial_supervised_ratio, run.stable_supervised_ratio):
        if not 0 <= ratio <= 1:
            parser.error("监督样本比例必须在 0 到 1 之间")
    if run.validation is not None:
        if not run.validation.is_file():
            parser.error("验证集不存在")
        if run.supervised and run.supervised.resolve() == run.validation.resolve():
            parser.error("训练与验证不能使用同一文件")
    if run.run_name is None:
        run.run_name = "supervised" if run.supervised else RunConfig.run_name
    if not run.run_name or run.run_name == ".." or Path(run.run_name).name != run.run_name:
        parser.error("--run-name 必须是单个目录名")
    for name in options:
        if getattr(run, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if not 0 < run.fast_simulations <= run.simulations:
        parser.error("--fast-simulations 必须在 [1, --simulations] 之间")
    if not 0 < run.full_search_prob <= 1:
        parser.error("--full-search-prob 必须在 (0, 1] 之间")
    if run.train_batch_size > min(REPLAY_BUFFER_CAPACITY, run.max_samples):
        parser.error("训练批次不能超过回放容量或累计样本上限")
    return run
