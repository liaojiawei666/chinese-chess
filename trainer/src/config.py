import argparse
from dataclasses import dataclass, field
from pathlib import Path

# 棋盘与局面编码
WIDTH, HEIGHT = 9, 10
SQUARES = WIDTH * HEIGHT
HISTORY = 7
PIECE_TYPES = 7
RED, BLACK = 1, -1
NO_CAPTURE_DRAW_MOVES = 120
STATE_CHANNELS = HISTORY + 2  # 棋盘历史、行棋方、连续未吃子步数

# 网络输入与输出
INPUT_CHANNELS = 2 * HISTORY * PIECE_TYPES + 2
ACTION_SIZE = SQUARES * SQUARES

# ResNet 主干
HIDDEN_CHANNELS = 128
RESIDUAL_BLOCKS = 10

# 策略头与胜和负预测头
POLICY_CHANNELS = 64  # 每个起点、终点的特征维度
VALUE_CHANNELS = 16   # WDL 头的卷积输出通道数
VALUE_HIDDEN_SIZE = 128

# 推理
MODEL_CHECK_INTERVAL_SECONDS = 1.0

# 经验回放
REPLAY_BUFFER_CAPACITY = 500_000  # 最多保留的样本数
MIN_REPLAY_SIZE = 50_000         # 开始训练前积累的样本数
REUSE_RATIO = 2.0                # 每个新增样本允许的平均采样次数

# 训练
TRAIN_BATCH_SIZE = 256
MIRROR_PROBABILITY = 0.5
LEARNING_RATE = 0.001
MIN_LEARNING_RATE = 0.0001
WARMUP_RATIO = 0.02  # 按累计接收样本数线性预热
WEIGHT_DECAY = 0.0001
GRAD_CLIP_NORM = 1.0
MODEL_PUBLISH_INTERVAL = 200  # 每隔多少个训练步发布推理权重
CHECKPOINT_INTERVAL = 5_000   # 每隔多少个训练步保存完整训练状态
LOG_INTERVAL = 100            # 每隔多少个训练步输出平均损失
MAX_SAMPLES = 50_000_000  # 监督学习和自对弈累计接收的样本总上限

# 模型存储
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "local/runs"
MODEL_DIR = RUNS_DIR / "default"
LOG_DIR = MODEL_DIR / "logs"

# Rust 进程与残局评估
ENGINE = ROOT / "local/target/release/engine"
ENDGAMES = DATA_DIR / "endgame/endgames.wins.json"
FIXED_EVALUATION_SET = DATA_DIR / "endgame/endgames.eval512.json"  # 按简单、中等、困难排序
EVALUATION_SIMULATIONS = 512
EVALUATION_INTERVAL = 15_000
ARENA_INTERVAL = 25_000
TRAINING_PHASE = "reinforcement"  # 当前接收样本的来源
EVALUATION_DIFFICULTIES = (5, 10)  # 简单、中等的最大杀棋步数，困难不设上限
EVALUATION_GAMES = 512
EVALUATION_BASE_LIMIT = 60  # 红黑双方每次落子各计一步
EVALUATION_EXTRA_MOVES = 10  # 长答案额外允许的步数
EVALUATION_PARALLEL_GAMES = 512
EVALUATION_BATCH_SIZE = 512
EVALUATION_SEED = 0
ARENA_OPENINGS = DATA_DIR / "arena/openings.json"
ARENA_SIMULATIONS = 128
ARENA_MAX_MOVES = 256


def evaluation_due(step: int) -> tuple[bool, bool]:
    """按全局步数分别判断是否解题、进行 Arena 对战。"""
    return step % EVALUATION_INTERVAL == 0, step % ARENA_INTERVAL == 0


@dataclass
class MctsPlayerConfig:
    num_simulations: int = 256
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.15
    dirichlet_fraction: float = 0.25
    min_dirichlet_fraction: float = 0.05
    temperature: float = 1.0
    min_temperature: float = 0.1
    # 双方每次落子各计一步，两个周期独立做余弦衰减。
    temperature_decay_moves: int = 80
    dirichlet_decay_moves: int = 120


@dataclass
class InferenceConfig:
    socket: str = "inference.sock"
    batch_size: int = 1024
    timeout_ms: int = 2  # 等待组批的时间，不限制模型推理时间


@dataclass
class PikafishPlayerConfig:
    executable: str = str(ROOT / "pikafish/Pikafish-Linux-x86-64-universal")
    threads: int = 1
    hash_mb: int = 16
    nodes: int = 10_000
    queue_capacity: int = 128  # 所有对局共用一个引擎进程


@dataclass
class SelfplayConfig:
    mode: str = field(default="selfplay", init=False)
    num_parallel_games: int = 2048
    game_queue_capacity: int = 32
    train_sample_batch_size: int = 4096
    train_sample_socket: str = "training.sock"
    player: MctsPlayerConfig = field(default_factory=MctsPlayerConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


@dataclass
class Endgame:
    fen: str
    winner: str
    max_moves: int  # 红黑双方每次落子各计一步


@dataclass
class EvaluationConfig:
    endgames: list[Endgame]
    mode: str = field(default="evaluate", init=False)
    num_parallel_games: int = EVALUATION_PARALLEL_GAMES
    player: MctsPlayerConfig = field(
        default_factory=lambda: MctsPlayerConfig(
            num_simulations=EVALUATION_SIMULATIONS,
            dirichlet_fraction=0.0,
            min_dirichlet_fraction=0.0,
            temperature=0.0,
            min_temperature=0.0,
        )
    )
    inference: InferenceConfig = field(
        default_factory=lambda: InferenceConfig(batch_size=EVALUATION_BATCH_SIZE, timeout_ms=1)
    )
    pikafish: PikafishPlayerConfig = field(default_factory=lambda: PikafishPlayerConfig(threads=2))


@dataclass
class ArenaConfig(EvaluationConfig):
    mode: str = field(default="arena", init=False)
    pikafish: None = field(default=None, init=False)

    def __post_init__(self):
        self.player.num_simulations = ARENA_SIMULATIONS


@dataclass
class RunConfig:
    run_name: str = "default"
    supervised: Path | None = None
    blocks: int = RESIDUAL_BLOCKS
    channels: int = HIDDEN_CHANNELS
    simulations: int = MctsPlayerConfig.num_simulations
    eval_simulations: int = EVALUATION_SIMULATIONS
    max_samples: int = MAX_SAMPLES
    parallel_games: int = SelfplayConfig.num_parallel_games
    train_batch_size: int = TRAIN_BATCH_SIZE
    infer_batch_size: int = InferenceConfig.batch_size

    def apply(self):
        """训练和 spawn 启动的推理进程各自初始化一次。"""
        global MODEL_DIR, LOG_DIR, RESIDUAL_BLOCKS, HIDDEN_CHANNELS
        global TRAIN_BATCH_SIZE, MAX_SAMPLES, EVALUATION_SIMULATIONS
        MODEL_DIR = RUNS_DIR / self.run_name
        LOG_DIR = MODEL_DIR / "logs"
        RESIDUAL_BLOCKS = self.blocks
        HIDDEN_CHANNELS = self.channels
        TRAIN_BATCH_SIZE = self.train_batch_size
        MAX_SAMPLES = self.max_samples
        EVALUATION_SIMULATIONS = self.eval_simulations

    def selfplay(self) -> SelfplayConfig:
        return SelfplayConfig(
            num_parallel_games=self.parallel_games,
            player=MctsPlayerConfig(num_simulations=self.simulations),
            inference=InferenceConfig(batch_size=self.infer_batch_size),
        )


def parse_args(args=None) -> RunConfig:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--run-name", help="实验目录名，同名恢复训练。监督模式默认 supervised，其余默认 default")
    parser.add_argument("--supervised", type=Path, help="先读取监督样本文件，再启动自对弈")
    options = {
        "blocks": "残差块数",
        "channels": "主干通道数",
        "simulations": "自对弈每步模拟次数",
        "eval_simulations": "评估每步模拟次数",
        "max_samples": "累计接收样本上限",
        "parallel_games": "自对弈并发局数",
        "train_batch_size": "训练批次大小",
        "infer_batch_size": "自对弈推理最大批次大小",
    }
    for name, help_text in options.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int,
                            default=getattr(RunConfig, name), help=help_text)
    run = RunConfig(**vars(parser.parse_args(args)))
    if run.run_name is None:
        run.run_name = "supervised" if run.supervised else RunConfig.run_name
    if not run.run_name or run.run_name == ".." or Path(run.run_name).name != run.run_name:
        parser.error("--run-name 必须是单个目录名")
    for name in options:
        if getattr(run, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    return run
