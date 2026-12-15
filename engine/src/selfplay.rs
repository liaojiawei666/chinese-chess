use tokio::sync::mpsc;
use tracing::debug;

use crate::rule::{ChessGame, Move};

use crate::player::evaluator::{EvalReq, Evaluator};
use crate::player::{compute_terminal_value, MctsPlayer, MctsPlayerConfig, Player};

pub struct TrainingSample {
    /// 落子前的棋局、最近走法和全部合法动作，格式与推理请求一致。
    pub input: EvalReq,
    /// 由选招权重归一化得到的 `(动作编号, 目标概率)`。
    pub policy: Vec<(u16, f32)>,
    /// 从样本行棋方视角记录的终局结果，胜为 `1`、负为 `-1`、和为 `0`。
    pub value: f32,
}

/// 将选招权重归一化为训练策略。
fn policy_target(visits: &[(Move, u32)]) -> Vec<(u16, f32)> {
    let total: f32 = visits.iter().map(|&(_, count)| count as f32).sum();
    if total == 0.0 {
        return visits
            .iter()
            .map(|(mv, _)| (mv.action(), 1.0 / visits.len() as f32))
            .collect();
    }
    visits
        .iter()
        .filter(|&&(_, count)| count > 0)
        .map(|&(mv, count)| (mv.action(), count as f32 / total))
        .collect()
}

/// 运行一局完整的自我对弈，返回训练样本。
pub async fn play_one_game(player: &mut MctsPlayer<impl Evaluator>) -> Vec<TrainingSample> {
    player.new_game();
    let mut game = ChessGame::start_pos();
    let mut samples = Vec::new();

    while !game.status().is_terminal() {
        let mv = player.best_move(&mut game).await;
        let legal_moves = game.legal_moves();
        samples.push(TrainingSample {
            input: EvalReq::from_game(&game, legal_moves),
            policy: policy_target(player.policy_weights()),
            value: 0.0, // 终局后按样本行棋方回填。
        });

        game.apply_move_with_options(mv, false, true)
            .expect("self-play move must be legal");
        player.apply_move(mv);
    }

    let status = game.status();
    for sample in &mut samples {
        sample.value = compute_terminal_value(status, sample.input.side_to_move);
    }
    samples
}

/// 自我对弈 worker：循环打局，通过 game_tx 发送完成的训练样本。
pub async fn selfplay_worker(
    worker_id: usize,
    evaluator: impl Evaluator,
    game_tx: mpsc::Sender<Vec<TrainingSample>>,
    config: MctsPlayerConfig,
) {
    let mut player = MctsPlayer::new(evaluator, config);
    let mut games_played = 0u32;
    loop {
        let samples = play_one_game(&mut player).await;
        games_played += 1;
        debug!(
            "worker {worker_id}: game #{games_played} done, {n} samples",
            n = samples.len()
        );

        if game_tx.send(samples).await.is_err() {
            break;
        }
    }
}

#[derive(Default)]
pub(crate) struct SelfplayStats {
    games: usize,
    moves: usize,
    red_wins: usize,
    black_wins: usize,
    draws: usize,
}

impl SelfplayStats {
    pub(crate) fn record(&mut self, moves: usize, red_value: f32) {
        self.games += 1;
        self.moves += moves;
        if red_value > 0.0 {
            self.red_wins += 1;
        } else if red_value < 0.0 {
            self.black_wins += 1;
        } else {
            self.draws += 1;
        }

        if self.games == 100 {
            tracing::info!(
                "selfplay games={} avg_moves={:.1} red_win_rate={}% black_win_rate={}% draw_rate={}%",
                self.games, self.moves as f64 / self.games as f64,
                self.red_wins, self.black_wins, self.draws
            );
            *self = Self::default();
        }
    }
}

#[test]
fn stats_count_finished_games_and_reset_after_report() {
    let mut stats = SelfplayStats::default();
    stats.record(30, 1.0);
    stats.record(41, -1.0);
    stats.record(50, 0.0);
    assert_eq!((stats.games, stats.moves), (3, 121));
    assert_eq!((stats.red_wins, stats.black_wins, stats.draws), (1, 1, 1));
    for _ in 3..100 {
        stats.record(30, 1.0);
    }
    assert_eq!((stats.games, stats.moves, stats.red_wins), (0, 0, 0));
}
