use rand::rngs::SmallRng;
use rand_distr::{Distribution, Gamma};

use crate::rule::{ChessGame, Color, GameStatus, Move};

use crate::inference::{Evaluator, EncodedPosition};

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
    pub q: f32,
    /// 根节点行棋方视角。
    pub outcome: Option<Outcome>,
}

enum Leaf {
    Proven(Proof),
    Pending(Vec<Move>, EncodedPosition),
}

impl Leaf {
    fn from_game(game: &mut ChessGame) -> Self {
        let status = game.status();
        if status.is_terminal() {
            return Self::Proven(Proof {
                outcome: terminal_outcome(status, game.board().side_to_move()),
                best_move: None,
            });
        }

        let moves = game.legal_moves();
        if let Some(mv) = game.find_immediate_mate(&moves) {
            return Self::Proven(Proof {
                outcome: Outcome::Win,
                best_move: Some(mv),
            });
        }

        let position = EncodedPosition::from_game(game, &moves);
        Self::Pending(moves, position)
    }

    async fn expand(self, evaluator: &mut impl Evaluator) -> anyhow::Result<(Node, f32)> {
        match self {
            Self::Proven(proof) => Ok((Node::proven(proof), proof.outcome.value())),
            Self::Pending(moves, position) => {
                let response = evaluator.evaluate(position).await?;
                Ok((Node::new(moves, response.legal_action_prob), response.value))
            }
        }
    }
}

struct Node {
    edges: Vec<Edge>,
    /// 当前节点行棋方视角。
    proof: Option<Proof>,
}

impl Node {
    fn new(moves: Vec<Move>, priors: Vec<f32>) -> Self {
        assert_eq!(moves.len(), priors.len(), "policy length mismatch");
        let edges = moves
            .into_iter()
            .zip(priors)
            .map(|(mv, prior)| Edge {
                mv,
                prior,
                visit_count: 0,
                total_value: 0.0,
                child: None,
            })
            .collect();
        Self { edges, proof: None }
    }

    fn proven(proof: Proof) -> Self {
        Self {
            edges: vec![],
            proof: Some(proof),
        }
    }

    fn infer_proof(&self) -> Option<Proof> {
        let mut draw = None;
        let mut unknown = false;
        for edge in &self.edges {
            match edge.outcome() {
                Some(Outcome::Win) => {
                    return Some(Proof {
                        outcome: Outcome::Win,
                        best_move: Some(edge.mv),
                    });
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
    ) -> anyhow::Result<SearchResult> {
        if self.root.is_none() {
            self.root = Some(Box::new(Leaf::from_game(game).expand(evaluator).await?.0));
        }
        let root = self.root.as_deref_mut().unwrap();
        if let Some(proof) = root.proof {
            return Ok(SearchResult::Proven(proof));
        }
        let edges = &root.edges;
        let sampled_noise =
            root_noise.and_then(|noise| Self::sample_root_noise(edges.len(), noise));
        let noise = sampled_noise
            .as_ref()
            .map(|(samples, fraction)| (samples.as_slice(), *fraction));

        for _ in 0..num_simulations {
            Self::simulate_once(root, game, c_puct, noise, evaluator).await?;
            if let Some(proof) = root.proof {
                return Ok(SearchResult::Proven(proof));
            }
        }
        Ok(SearchResult::Unproven(
            root.edges
                .iter()
                .map(|e| EdgeStats {
                    mv: e.mv,
                    visits: e.visit_count,
                    q: e.q(),
                    outcome: e.outcome(),
                })
                .collect(),
        ))
    }

    /// 执行一次 MCTS 模拟，更新路径统计并恢复根局面。
    async fn simulate_once(
        root: &mut Node,
        game: &mut ChessGame,
        c_puct: f32,
        mut noise: Option<(&[f32], f32)>,
        evaluator: &mut impl Evaluator,
    ) -> anyhow::Result<()> {
        let mut path = Vec::new();
        let mut cur = &mut *root;
        let slot = loop {
            let index = select_edge(&cur.edges, c_puct, noise.take());
            let edge = &mut cur.edges[index];
            let result = if edge.child.is_none() {
                game.apply_legal_move(edge.mv)
            } else {
                game.apply_legal_move_without_judge(edge.mv)
            };
            result.expect("legal MCTS edge");
            path.push(index);
            if edge.child.is_none() {
                break &mut edge.child;
            }
            cur = edge.child.as_deref_mut().unwrap();
        };
        // 保存叶局面，等待推理前恢复棋局。
        let leaf = Leaf::from_game(game);
        for _ in &path {
            game.undo_move();
        }
        let (node, value) = leaf.expand(evaluator).await?;
        *slot = Some(Box::new(node));
        Self::backpropagate(root, &path, value);
        Ok(())
    }

    pub fn apply_move(&mut self, mv: Move) {
        self.root = self
            .root
            .take()
            .and_then(|root| root.edges.into_iter().find(|e| e.mv == mv)?.child);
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
    match status {
        GameStatus::Win { winner, .. } if winner == side_to_move => Outcome::Win,
        GameStatus::Win { .. } => Outcome::Loss,
        GameStatus::Draw { .. } => Outcome::Draw,
        GameStatus::Ongoing => unreachable!("terminal_outcome called on ongoing game"),
    }
}

#[cfg(test)]
mod solver_tests {
    use super::*;
    use crate::inference::UniformEvaluator;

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
    async fn mate_is_proven_without_simulation_or_evaluation() {
        struct NoEvaluation;
        impl Evaluator for NoEvaluation {
            async fn evaluate(&self, _: EncodedPosition) -> anyhow::Result<crate::inference::Evaluation> {
                panic!("mate should skip evaluation")
            }
        }

        let mut game = ChessGame::from_fen("4k4/3R5/5R3/9/9/4P4/9/9/9/4K4 w").unwrap();
        let mut tree = Mcts::new();
        let SearchResult::Proven(proof) = tree
            .search(&mut game, 0, 1.5, &mut NoEvaluation, None)
            .await
            .unwrap()
        else {
            panic!("expected mate")
        };
        assert_eq!(proof.outcome, Outcome::Win);
        let mv = proof.best_move.unwrap();
        assert_eq!(game.moves().count(), 0);
        assert!(!game.status().is_terminal());
        assert!(game.apply_move(mv).unwrap().is_terminal());
        tree.apply_move(mv);
        assert!(matches!(
            tree.search(&mut game, 0, 1.5, &mut UniformEvaluator, None)
                .await
                .unwrap(),
            SearchResult::Proven(Proof {
                outcome: Outcome::Loss,
                best_move: None
            })
        ));
    }
}
