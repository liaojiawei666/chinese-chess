use std::future::Future;

use rand::rngs::SmallRng;
use rand_distr::{Distribution, Gamma};

use crate::rule::{ChessGame, Color, GameStatus, Move};

use super::evaluator::{EvalReq, Evaluator};

pub struct RootNoise<'a> {
    /// 根节点狄利克雷噪声的浓度参数。
    pub alpha: f32,
    /// 本次搜索的根节点先验中噪声所占的比例。
    pub fraction: f32,
    /// 本次根节点噪声采样使用的随机数生成器。
    pub rng: &'a mut SmallRng,
}

pub struct Mcts {
    root: Option<Box<Node>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Win,
    Loss,
    Draw,
}

impl Outcome {
    fn value(self) -> f32 {
        match self {
            Self::Win => 1.,
            Self::Loss => -1.,
            Self::Draw => 0.,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Proof {
    pub outcome: Outcome,
    pub best_move: Option<Move>,
}

pub enum SearchResult {
    Proven(Proof),
    Unproven(Vec<EdgeStats>),
}

pub struct EdgeStats {
    pub mv: Move,
    pub visits: u32,
    /// 根节点行棋方视角。
    pub outcome: Option<Outcome>,
}

struct Node {
    edges: Vec<Edge>,
    /// 当前节点行棋方视角。
    proof: Option<Proof>,
}

impl Node {
    fn infer_proof(&self) -> Option<Proof> {
        let mut draw = None;
        let mut unknown = false;
        for edge in &self.edges {
            match edge.outcome() {
                Some(Outcome::Win) => {
                    return Some(Proof {
                        outcome: Outcome::Win,
                        best_move: Some(edge.mv),
                    })
                }
                Some(Outcome::Draw) => draw = Some(edge.mv),
                Some(Outcome::Loss) => {}
                None => unknown = true,
            }
        }
        if unknown {
            return None;
        }
        Some(Proof {
            outcome: if draw.is_some() {
                Outcome::Draw
            } else {
                Outcome::Loss
            },
            best_move: Some(draw.unwrap_or(self.edges.first()?.mv)),
        })
    }
}

struct Edge {
    /// 从父局面走到子局面的走法。
    mv: Move,
    /// 从评估结果得到的先验概率。
    prior: f32,
    /// 搜索模拟经过这条边的次数。
    visit_count: u32,
    /// 从父节点行棋方视角累计的价值。
    total_value: f32,
    child: Option<Box<Node>>,
}

impl Edge {
    fn outcome(&self) -> Option<Outcome> {
        Some(match self.child.as_ref()?.proof?.outcome {
            Outcome::Loss => Outcome::Win,
            Outcome::Win => Outcome::Loss,
            Outcome::Draw => Outcome::Draw,
        })
    }
    fn q(&self) -> f32 {
        if self.visit_count == 0 {
            0.0
        } else {
            self.total_value / self.visit_count as f32
        }
    }
}

/// 噪声样本按出边顺序排列，与混合比例一起传入。
fn select_edge(edges: &[Edge], c_puct: f32, noise: Option<(&[f32], f32)>) -> usize {
    let mut selected = None;
    let mut max_score = f32::NEG_INFINITY;
    let total_visits: f32 = edges.iter().map(|edge| edge.visit_count as f32).sum();
    let exploration = c_puct * (1.0 + total_visits).sqrt();

    for (i, edge) in edges.iter().enumerate() {
        if edge.outcome().is_some() {
            continue;
        }
        let prior = match noise {
            Some((samples, fraction)) => (1.0 - fraction) * edge.prior + fraction * samples[i],
            None => edge.prior,
        };
        let score = edge.q() + exploration * prior / (1.0 + edge.visit_count as f32);
        if score > max_score {
            max_score = score;
            selected = Some(i);
        }
    }
    selected.expect("unproven node needs an unresolved move")
}

impl Mcts {
    pub fn new() -> Self {
        Self { root: None }
    }

    /// 搜索当前局面，返回证明或未决局面的出边统计。
    pub async fn search(
        &mut self,
        game: &mut ChessGame,
        num_simulations: usize,
        c_puct: f32,
        evaluator: &mut impl Evaluator,
        root_noise: Option<RootNoise<'_>>,
    ) -> SearchResult {
        if self.root.is_none() {
            self.root = Some(Box::new(Self::expand_leaf(game, evaluator).await.0));
        }
        let root = self.root.as_deref_mut().unwrap();
        if let Some(proof) = root.proof {
            return SearchResult::Proven(proof);
        }
        let edges = &root.edges;
        let sampled_noise =
            root_noise.and_then(|noise| Self::sample_root_noise(edges.len(), noise));
        let noise = sampled_noise
            .as_ref()
            .map(|(samples, fraction)| (samples.as_slice(), *fraction));

        for _ in 0..num_simulations {
            Self::simulate_once(root, game, c_puct, noise, evaluator).await;
            if let Some(proof) = root.proof {
                return SearchResult::Proven(proof);
            }
        }
        SearchResult::Unproven(
            root.edges
                .iter()
                .map(|e| EdgeStats {
                    mv: e.mv,
                    visits: e.visit_count,
                    outcome: e.outcome(),
                })
                .collect(),
        )
    }

    /// 执行一次 MCTS 模拟，更新路径统计并恢复根局面。
    async fn simulate_once(
        root: &mut Node,
        game: &mut ChessGame,
        c_puct: f32,
        mut noise: Option<(&[f32], f32)>,
        evaluator: &mut impl Evaluator,
    ) {
        let mut path = Vec::new();
        let mut cur = &mut *root;
        let slot = loop {
            let index = select_edge(&cur.edges, c_puct, noise.take());
            let edge = &mut cur.edges[index];
            game.apply_move_with_options(edge.mv, false, edge.child.is_none())
                .expect("legal MCTS edge");
            path.push(index);
            if edge.child.is_none() {
                break &mut edge.child;
            }
            cur = edge.child.as_deref_mut().unwrap();
        };
        // 请求已保存叶局面，等待推理前恢复棋局。
        let expansion = Self::expand_leaf(game, evaluator);
        for _ in &path {
            game.undo_move();
        }
        let (node, value) = expansion.await;
        *slot = Some(Box::new(node));
        Self::backpropagate(root, &path, value);
    }

    pub fn apply_move(&mut self, mv: Move) {
        self.root = self
            .root
            .take()
            .and_then(|root| root.edges.into_iter().find(|e| e.mv == mv)?.child);
    }

    /// 立即读取叶局面，返回可在撤销试走后等待的评估任务。
    fn expand_leaf<'a>(
        game: &mut ChessGame,
        evaluator: &'a mut impl Evaluator,
    ) -> impl Future<Output = (Node, f32)> + Send + 'a {
        let status = game.status();
        let side_to_move = game.board().side_to_move();
        let position = (!status.is_terminal()).then(|| {
            let legal_moves = game.legal_moves();
            let request = EvalReq::from_game(game, legal_moves.iter().copied());
            (legal_moves, request)
        });

        async move {
            let Some((legal_moves, request)) = position else {
                let outcome = terminal_outcome(status, side_to_move);
                return (
                    Node {
                        edges: vec![],
                        proof: Some(Proof {
                            outcome,
                            best_move: None,
                        }),
                    },
                    outcome.value(),
                );
            };
            let response = evaluator.evaluate(request).await;
            assert_eq!(
                legal_moves.len(),
                response.legal_action_prob.len(),
                "policy length mismatch"
            );
            let edges = legal_moves
                .into_iter()
                .zip(response.legal_action_prob)
                .map(|(mv, prior)| Edge {
                    mv,
                    prior,
                    visit_count: 0,
                    total_value: 0.0,
                    child: None,
                })
                .collect();
            (Node { edges, proof: None }, response.value)
        }
    }

    /// 自底向上回传，只有子节点首次得到证明时才检查父节点。
    fn backpropagate(node: &mut Node, path: &[usize], leaf_value: f32) -> f32 {
        let Some((&index, rest)) = path.split_first() else {
            return leaf_value;
        };
        let edge = &mut node.edges[index];
        let child = edge.child.as_deref_mut().unwrap();
        let value = -Self::backpropagate(child, rest, leaf_value);
        edge.visit_count += 1;
        edge.total_value += value;
        if child.proof.is_some() {
            node.proof = node.infer_proof();
        }
        node.proof.map_or(value, |p| p.outcome.value())
    }

    /// 为本次搜索采样一组根节点噪声，并保留选边时使用的混合比例。
    fn sample_root_noise(edge_count: usize, noise: RootNoise<'_>) -> Option<(Vec<f32>, f32)> {
        let RootNoise {
            alpha,
            fraction,
            rng,
        } = noise;
        if !(0.0 < fraction && fraction <= 1.0) {
            return None;
        }
        let gamma = Gamma::new(f64::from(alpha), 1.0).ok()?;
        let noise: Vec<f64> = (0..edge_count).map(|_| gamma.sample(rng)).collect();
        let total: f64 = noise.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return None;
        }
        let samples = noise
            .into_iter()
            .map(|sample| (sample / total) as f32)
            .collect();
        Some((samples, fraction))
    }
}

/// 将终局状态转换为指定行棋方视角的价值。
pub(crate) fn compute_terminal_value(status: GameStatus, side_to_move: Color) -> f32 {
    terminal_outcome(status, side_to_move).value()
}

fn terminal_outcome(status: GameStatus, side_to_move: Color) -> Outcome {
    match status.winner() {
        Some(winner) if winner == side_to_move => Outcome::Win,
        Some(_) => Outcome::Loss,
        None => Outcome::Draw,
    }
}

#[cfg(test)]
mod solver_tests {
    use super::super::evaluator::UniformEvaluator;
    use super::*;

    #[test]
    fn proof_requires_all_replies_except_for_a_winning_move() {
        use Outcome::*;
        let moves = ChessGame::start_pos().legal_moves();
        let infer = |outcomes: &[Option<Outcome>]| {
            let edges = outcomes
                .iter()
                .zip(&moves)
                .map(|(&outcome, &mv)| Edge {
                    mv,
                    prior: 0.,
                    visit_count: 0,
                    total_value: 0.,
                    child: outcome.map(|outcome| {
                        Box::new(Node {
                            edges: vec![],
                            proof: Some(Proof {
                                outcome,
                                best_move: None,
                            }),
                        })
                    }),
                })
                .collect();
            Node { edges, proof: None }
                .infer_proof()
                .map(|p| (p.outcome, p.best_move.unwrap()))
        };
        assert_eq!(infer(&[Some(Win), None]), None);
        assert_eq!(infer(&[Some(Draw), None]), None);
        assert_eq!(infer(&[Some(Win), Some(Draw)]), Some((Draw, moves[1])));
        assert_eq!(infer(&[Some(Win), Some(Win)]).unwrap().0, Loss);
        assert_eq!(infer(&[None, Some(Loss)]), Some((Win, moves[1])));
    }

    #[tokio::test]
    async fn mate_stops_search_and_preserves_terminal_child() {
        let mut game = ChessGame::from_fen("4k4/3R5/5R3/9/9/4P4/9/9/9/4K4 w").unwrap();
        let mut tree = Mcts::new();
        let SearchResult::Proven(proof) = tree
            .search(&mut game, 128, 1.5, &mut UniformEvaluator, None)
            .await
        else {
            panic!("expected mate")
        };
        assert_eq!(proof.outcome, Outcome::Win);
        let mv = proof.best_move.unwrap();
        assert!(
            tree.root
                .as_ref()
                .unwrap()
                .edges
                .iter()
                .map(|e| e.visit_count)
                .sum::<u32>()
                < 128
        );
        assert!(game.apply_move(mv).unwrap().is_terminal());
        tree.apply_move(mv);
        assert!(matches!(
            tree.search(&mut game, 0, 1.5, &mut UniformEvaluator, None)
                .await,
            SearchResult::Proven(Proof {
                outcome: Outcome::Loss,
                best_move: None
            })
        ));
    }
}
