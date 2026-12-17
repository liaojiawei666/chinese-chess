use rand::distr::{Distribution, weighted::WeightedIndex};
use rand::{Rng, SeedableRng, rngs::SmallRng};

use super::mcts::{Mcts, Outcome, RootNoise, SearchResult};
use crate::inference::Evaluator;
use crate::rule::{ChessGame, Move};

#[derive(Clone, Copy, serde::Deserialize)]
pub struct MctsPlayerConfig {
    pub num_simulations: usize,
    /// 快搜步模拟次数，要求 `0 < fast_simulations <= num_simulations`。
    pub fast_simulations: usize,
    /// 高搜步概率，要求在 `(0, 1]`。
    pub full_search_prob: f32,
    pub c_puct: f32,
    pub dirichlet_alpha: f32,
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
    policy_edges: Vec<(Move, u32, f32)>,
    last_search_full: bool,
}

impl<E: Evaluator> MctsPlayer<E> {
    pub fn new(evaluator: E, config: MctsPlayerConfig) -> Self {
        assert!(
            0 < config.fast_simulations && config.fast_simulations <= config.num_simulations,
            "fast_simulations must be in 1..=num_simulations"
        );
        assert!(
            0.0 < config.full_search_prob && config.full_search_prob <= 1.0,
            "full_search_prob must be in (0, 1]"
        );
        Self {
            evaluator,
            config,
            mcts: Mcts::new(),
            rng: SmallRng::from_os_rng(),
            policy_edges: Vec::new(),
            last_search_full: false,
        }
    }

    /// 新局重置搜索状态，继续使用当前评估器和配置。
    pub fn new_game(&mut self) {
        self.mcts = Mcts::new();
        self.policy_edges.clear();
        self.last_search_full = false;
    }

    /// 同步棋局已接受的走法并复用对应子树。
    pub fn apply_move(&mut self, mv: Move) {
        self.mcts.apply_move(mv);
        self.policy_edges.clear();
        self.last_search_full = false;
    }

    /// 最近一次搜索的候选边统计 `(mv, visits, q)`。已证明时仅保留证明走法。
    pub fn policy_edges(&self) -> &[(Move, u32, f32)] {
        &self.policy_edges
    }

    /// 最近一次搜索是否为高模拟步（Playout Cap Randomization）。
    pub(crate) fn last_search_full(&self) -> bool {
        self.last_search_full
    }

    pub async fn select_move(&mut self, game: &mut ChessGame) -> anyhow::Result<Move> {
        let config = self.config;
        let (temperature, fraction) = config.exploration(game.moves().count());
        let is_full = self.rng.random::<f32>() < config.full_search_prob;
        let simulations = if is_full {
            config.num_simulations
        } else {
            config.fast_simulations
        };
        let noise = (is_full && fraction > 0.0).then_some(RootNoise {
            alpha: config.dirichlet_alpha,
            fraction,
            rng: &mut self.rng,
        });
        let result = self
            .mcts
            .search(
                game,
                simulations,
                config.c_puct,
                &mut self.evaluator,
                noise,
            )
            .await?;
        self.last_search_full = is_full;
        self.policy_edges = match result {
            SearchResult::Proven(proof) => {
                vec![(
                    proof.best_move.expect("cannot play a terminal position"),
                    1,
                    match proof.outcome {
                        Outcome::Win => 1.0,
                        Outcome::Loss => -1.0,
                        Outcome::Draw => 0.0,
                    },
                )]
            }
            SearchResult::Unproven(edges) => edges
                .into_iter()
                .filter(|e| e.outcome != Some(Outcome::Loss))
                .map(|e| (e.mv, e.visits, e.q))
                .collect(),
        };
        Ok(sample_with_temperature(
            &self.policy_edges,
            temperature,
            &mut self.rng,
        ))
    }
}

/// 按访问次数的 1/temperature 次幂采样走法。
fn sample_with_temperature(
    edges: &[(Move, u32, f32)],
    temperature: f32,
    rng: &mut impl Rng,
) -> Move {
    let &(best_move, max_visits, _) = edges
        .iter()
        .max_by_key(|(_, count, _)| *count)
        .expect("self-play needs a legal move");
    if temperature <= 0.0 || max_visits == 0 {
        return best_move;
    }

    // 用最大访问次数缩放权重，保证最大权重为 1。
    let exponent = f64::from(temperature).recip();
    let weights = edges
        .iter()
        .map(|&(_, count, _)| (f64::from(count) / f64::from(max_visits)).powf(exponent));
    let distribution = WeightedIndex::new(weights).expect("invalid self-play temperature");
    edges[distribution.sample(rng)].0
}

#[test]
fn exploration_decays_and_stays_at_minimum() {
    let config = MctsPlayerConfig {
        num_simulations: 256,
        fast_simulations: 256,
        full_search_prob: 1.0,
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
