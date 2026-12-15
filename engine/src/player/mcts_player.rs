use rand::distributions::{Distribution, WeightedIndex};
use rand::{rngs::SmallRng, Rng, SeedableRng};

use super::evaluator::Evaluator;
use super::mcts::{Mcts, Outcome, RootNoise, SearchResult};
use super::Player;
use crate::rule::{ChessGame, Move};

#[derive(Clone, Copy, serde::Deserialize)]
pub struct MctsPlayerConfig {
    pub num_simulations: usize,
    pub c_puct: f32,
    pub dirichlet_alpha: f32,
    #[serde(alias = "dirichlet_epsilon")]
    pub dirichlet_fraction: f32,
    #[serde(default)]
    pub min_dirichlet_fraction: f32,
    pub temperature: f32,
    #[serde(default)]
    pub min_temperature: f32,
    #[serde(default)]
    pub temperature_decay_moves: usize,
    #[serde(default)]
    pub dirichlet_decay_moves: usize,
}

impl MctsPlayerConfig {
    /// 按双方已落子的总步数衰减。周期为 0 时保持初值。
    fn exploration(&self, moves_played: usize) -> (f32, f32) {
        let decay = |start: f32, end: f32, duration: usize| {
            if duration == 0 {
                return start;
            }
            if moves_played >= duration {
                return end;
            }
            let progress = moves_played as f32 / duration as f32;
            let ratio = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
            end + (start - end) * ratio
        };
        (
            decay(
                self.temperature,
                self.min_temperature,
                self.temperature_decay_moves,
            ),
            decay(
                self.dirichlet_fraction,
                self.min_dirichlet_fraction,
                self.dirichlet_decay_moves,
            ),
        )
    }
}

pub struct MctsPlayer<E> {
    evaluator: E,
    config: MctsPlayerConfig,
    mcts: Mcts,
    rng: SmallRng,
    weights: Vec<(Move, u32)>,
}

impl<E: Evaluator> MctsPlayer<E> {
    pub fn new(evaluator: E, config: MctsPlayerConfig) -> Self {
        Self {
            evaluator,
            config,
            mcts: Mcts::new(),
            rng: SmallRng::from_entropy(),
            weights: Vec::new(),
        }
    }

    /// 新局只重置搜索状态，继续使用当前评估器和配置。
    pub fn new_game(&mut self) {
        self.mcts = Mcts::new();
        self.weights.clear();
    }

    /// 选招和训练共用的权重。已证明时仅保留证明走法，否则使用候选走法访问次数。
    pub fn policy_weights(&self) -> &[(Move, u32)] {
        &self.weights
    }
}

impl<E: Evaluator> Player for MctsPlayer<E> {
    async fn new_game(&mut self) -> anyhow::Result<()> {
        MctsPlayer::new_game(self);
        Ok(())
    }

    async fn best_move(&mut self, game: &mut ChessGame) -> Move {
        let config = self.config;
        let (temperature, fraction) = config.exploration(game.moves().count());
        let noise = (fraction > 0.0).then_some(RootNoise {
            alpha: config.dirichlet_alpha,
            fraction,
            rng: &mut self.rng,
        });
        let result = self
            .mcts
            .search(
                game,
                config.num_simulations,
                config.c_puct,
                &mut self.evaluator,
                noise,
            )
            .await;
        self.weights = match result {
            SearchResult::Proven(proof) => {
                vec![(proof.best_move.expect("cannot play a terminal position"), 1)]
            }
            SearchResult::Unproven(edges) => edges
                .into_iter()
                .filter(|e| e.outcome != Some(Outcome::Loss))
                .map(|e| (e.mv, e.visits))
                .collect(),
        };
        sample_with_temperature(&self.weights, temperature, &mut self.rng)
    }

    // 评估对战通过 try_best_move 选招，自对弈直接使用 best_move。
    async fn try_best_move(&mut self, game: &mut ChessGame) -> anyhow::Result<Move> {
        let start = std::time::Instant::now();
        let mv = self.best_move(game).await;
        let notation = super::uci_move(mv);
        tracing::info!(
            ply = game.moves().count() + 1,
            mcts_move = std::str::from_utf8(&notation)?,
            elapsed_ms = start.elapsed().as_millis() as u64,
            "MCTS 选招"
        );
        Ok(mv)
    }

    fn apply_move(&mut self, mv: Move) {
        self.mcts.apply_move(mv);
        self.weights.clear();
    }
}

/// 按访问次数的 1/temperature 次幂采样走法。
fn sample_with_temperature(visits: &[(Move, u32)], temperature: f32, rng: &mut impl Rng) -> Move {
    let &(best_move, max_visits) = visits
        .iter()
        .max_by_key(|(_, count)| *count)
        .expect("self-play needs a legal move");
    if temperature <= 0.0 || max_visits == 0 {
        return best_move;
    }

    // 用最大访问次数缩放权重，保证最大权重为 1。
    let exponent = f64::from(temperature).recip();
    let weights = visits
        .iter()
        .map(|&(_, count)| (f64::from(count) / f64::from(max_visits)).powf(exponent));
    let distribution = WeightedIndex::new(weights).expect("invalid self-play temperature");
    visits[distribution.sample(rng)].0
}

#[test]
fn exploration_decays_and_stays_at_minimum() {
    let config = MctsPlayerConfig {
        num_simulations: 256,
        c_puct: 1.5,
        dirichlet_alpha: 0.15,
        dirichlet_fraction: 0.25,
        min_dirichlet_fraction: 0.05,
        temperature: 1.0,
        min_temperature: 0.1,
        temperature_decay_moves: 80,
        dirichlet_decay_moves: 120,
    };
    assert_eq!(config.exploration(0), (1.0, 0.25));
    assert!((config.exploration(40).0 - 0.55).abs() < 1e-6);
    assert!((config.exploration(60).1 - 0.15).abs() < 1e-6);
    let (temperature, fraction) = config.exploration(80);
    assert_eq!(temperature, 0.1);
    assert!((fraction - 0.1).abs() < 1e-6);
    assert_eq!(config.exploration(120), (0.1, 0.05));
    assert_eq!(config.exploration(150), (0.1, 0.05));
}
