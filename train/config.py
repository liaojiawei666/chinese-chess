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

# 主干网络默认值
DEFAULT_ARCH = "resnet"
ARCHITECTURES = ("base", "resnet", "hybrid")
HIDDEN_CHANNELS = 192
RESIDUAL_BLOCKS = 15
ATTENTION_HEADS = 4
ATTENTION_FFN_RATIO = 2


@dataclass(frozen=True)
class ModelConfig:
    arch: str = DEFAULT_ARCH
    blocks: int = RESIDUAL_BLOCKS
    channels: int = HIDDEN_CHANNELS
    num_heads: int = ATTENTION_HEADS
    ffn_ratio: int = ATTENTION_FFN_RATIO

    def __post_init__(self):
        if self.arch not in ARCHITECTURES:
            raise ValueError(f"未知网络架构 {self.arch}")
        if min(self.blocks, self.channels, self.num_heads, self.ffn_ratio) < 1:
            raise ValueError("网络尺寸必须为正整数")
        if self.arch == "hybrid" and self.channels % self.num_heads:
            raise ValueError(f"hybrid 的通道数必须能被 {self.num_heads} 整除")


# 策略头与胜和负预测头
POLICY_CHANNELS = 64  # 每个起点、终点的特征维度
VALUE_CHANNELS = 16   # WDL 头的卷积输出通道数
VALUE_HIDDEN_SIZE = 128

# 经验回放
REPLAY_BUFFER_CAPACITY = 500_000  # 最多保留的样本数
MIN_REPLAY_SIZE = 50_000          # 开始训练前积累的样本数
REUSE_RATIO = 2.0                 # 每个新增样本允许的平均采样次数

# 训练默认值
TRAIN_BATCH_SIZE = 512
MIRROR_PROBABILITY = 0.5
LEARNING_RATE = 0.0005
MIN_LEARNING_RATE = 0.00003
WARMUP_RATIO = 0.02  # 按训练进度线性预热
WEIGHT_DECAY = 0.0001
GRAD_CLIP_NORM = 1.0
MODEL_SYNC_INTERVAL = 200   # 每隔多少个训练步向自对弈推理线程同步内存权重
CHECKPOINT_INTERVAL = 1_250 # 每隔多少个训练步保存完整训练状态
LOG_INTERVAL = 100          # 每隔多少个训练步输出平均损失
MAX_SAMPLES = 12_500_000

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
    max_batch_size: int = 1024
    input_slots: int = 4
    output_slots: int = 4
    timeout_ms: int = 3  # 等待组批的时间，不限制模型推理时间


def default_parallel_games(infer_batch_size: int) -> int:
    return infer_batch_size * InferenceConfig.input_slots


@dataclass
class SelfplayConfig:
    num_parallel_games: int = default_parallel_games(InferenceConfig.max_batch_size)
    game_queue_capacity: int = 32
    player: MctsPlayerConfig = field(default_factory=MctsPlayerConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


@dataclass
class RunConfig:
    run_name: str | None = None
    runs_dir: Path = RUNS_DIR
    supervised: Path | None = None
    validation: Path | None = None
    init_weights: Path | None = None
    epochs: int = 1
    max_samples: int = MAX_SAMPLES
    capacity: int = REPLAY_BUFFER_CAPACITY
    min_size: int = MIN_REPLAY_SIZE
    reuse_ratio: float = REUSE_RATIO
    arch: str = DEFAULT_ARCH
    blocks: int = RESIDUAL_BLOCKS
    channels: int = HIDDEN_CHANNELS
    simulations: int = MctsPlayerConfig.num_simulations
    fast_simulations: int = MctsPlayerConfig.fast_simulations
    full_search_prob: float = MctsPlayerConfig.full_search_prob
    parallel_games: int | None = None
    train_batch_size: int = TRAIN_BATCH_SIZE
    infer_batch_size: int = InferenceConfig.max_batch_size

    def __post_init__(self) -> None:
        if self.run_name is None:
            self.run_name = self.mode + (f"-{self.arch}" if self.arch != DEFAULT_ARCH else "")
        if self.parallel_games is None:
            self.parallel_games = default_parallel_games(self.infer_batch_size)

    @property
    def model_config(self) -> ModelConfig:
        return ModelConfig(self.arch, self.blocks, self.channels)

    @property
    def mode(self) -> str:
        return "supervised" if self.supervised else "reinforcement"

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
            inference=InferenceConfig(max_batch_size=self.infer_batch_size),
        )


def parse_args(args=None) -> RunConfig:
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run-name")
    common.add_argument("--validation", type=Path)
    common.add_argument("--init-weights", type=Path)
    common.add_argument("--arch", choices=ARCHITECTURES, default=DEFAULT_ARCH)
    common.add_argument("--blocks", type=int, default=RESIDUAL_BLOCKS)
    common.add_argument("--channels", type=int, default=HIDDEN_CHANNELS)
    common.add_argument("--train-batch-size", type=int, default=TRAIN_BATCH_SIZE)

    sl = modes.add_parser("supervised", parents=[common])
    sl.add_argument("--data", dest="supervised", type=Path, default=DATA_DIR / "supervised/train.bin")
    sl.add_argument("--epochs", type=int, default=1)

    rl = modes.add_parser("reinforcement", parents=[common])
    for key in ("max_samples", "capacity", "min_size", "simulations", "fast_simulations",
                "parallel_games", "infer_batch_size", "reuse_ratio", "full_search_prob"):
        default = getattr(RunConfig, key)
        rl.add_argument("--" + key.replace("_", "-"), type=float if isinstance(default, float) else int,
                        default=default)

    run = RunConfig(**vars(parser.parse_args(args)))
    if not run.run_name or run.run_name == ".." or Path(run.run_name).name != run.run_name:
        parser.error("--run-name 必须是单个目录名")
    for path in (run.supervised, run.validation, run.init_weights):
        if path and not path.is_file():
            parser.error(f"文件不存在 {path}")
    if run.supervised and run.validation and run.supervised.samefile(run.validation):
        parser.error("训练与验证不能使用同一文件")
    try:
        _ = run.model_config
    except ValueError as exc:
        parser.error(str(exc))
    if min(run.epochs, run.train_batch_size, run.parallel_games, run.infer_batch_size,
           run.max_samples, run.min_size) <= 0:
        parser.error("训练、推理和采样数量必须为正数")
    if not run.supervised and (run.capacity < run.train_batch_size or not 0 < run.reuse_ratio < float("inf")):
        parser.error("回放容量不足或复用率无效")
    if not 0 < run.fast_simulations <= run.simulations or not 0 < run.full_search_prob <= 1:
        parser.error("快搜次数或高搜概率无效")
    return run
