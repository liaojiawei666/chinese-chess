use crate::rule::Move;

/// 自对弈生成策略标签时的剪枝参数。访问次数最多的走法始终保留。
#[derive(Clone, Copy, serde::Deserialize)]
#[serde(default)]
pub struct PolicyConfig {
    /// 其他走法至少需要的访问次数。
    pub min_visits: u32,
    /// 访问占比低于 visit_ratio 且落后首选走法的 Q 值超过此阈值时剪枝。
    pub q_diff: f32,
    pub visit_ratio: f32,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            min_visits: 2,
            q_diff: 0.15,
            visit_ratio: 0.05,
        }
    }
}

impl PolicyConfig {
    /// 对候选边做轻度 Q 剪枝后按访问次数归一化为训练策略。
    pub(super) fn target(&self, edges: &[(Move, u32, f32)]) -> Vec<(u16, f32)> {
        let total: u32 = edges.iter().map(|&(_, count, _)| count).sum();
        if total == 0 {
            return edges
                .iter()
                .map(|&(mv, _, _)| (mv.action(), 1.0 / edges.len() as f32))
                .collect();
        }
        let &(best_mv, _, best_q) = edges
            .iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)))
            .expect("policy target needs at least one edge");
        if edges.len() == 1 {
            return vec![(best_mv.action(), 1.0)];
        }

        let total_f = total as f32;
        let kept: Vec<(Move, u32)> = edges
            .iter()
            .filter(|&&(mv, count, q)| {
                if mv == best_mv {
                    return count > 0;
                }
                if count < self.min_visits {
                    return false;
                }
                let low_ratio = (count as f32) / total_f < self.visit_ratio;
                let much_worse = (best_q - q) > self.q_diff;
                !(low_ratio && much_worse)
            })
            .map(|&(mv, count, _)| (mv, count))
            .collect();

        let kept_total: f32 = kept.iter().map(|&(_, count)| count as f32).sum();
        if kept_total == 0.0 {
            return vec![(best_mv.action(), 1.0)];
        }
        kept.into_iter()
            .map(|(mv, count)| (mv.action(), count as f32 / kept_total))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rule::ChessGame;

    #[test]
    fn custom_thresholds_keep_low_visit_moves() {
        let moves = ChessGame::start_pos().legal_moves();
        let config: PolicyConfig =
            serde_json::from_str(r#"{"min_visits":1,"visit_ratio":0.0}"#).unwrap();
        let edges = [(moves[0], 99, 0.9), (moves[1], 1, 0.1)];
        assert_eq!(
            config.target(&edges),
            [(moves[0].action(), 0.99), (moves[1].action(), 0.01)]
        );
    }

    #[test]
    fn policy_target_prunes_single_visit_and_low_q_noise_edges() {
        let moves = ChessGame::start_pos().legal_moves();
        let (a, b, c, d, e) = (moves[0], moves[1], moves[2], moves[3], moves[4]);
        // total = 450 + 120 + 15 + 12 + 1 = 598
        // d: ratio = 12/598 ≈ 2.0% < 5%, Q diff = 0.20 - (-0.15) = 0.35 > 0.15 -> pruned
        // e: visits = 1 < 2 -> pruned
        // c: ratio = 15/598 ≈ 2.5% < 5%, Q diff = 0.08 <= 0.15 -> kept
        let policy = PolicyConfig::default().target(&[
            (a, 450, 0.20),
            (b, 120, 0.16),
            (c, 15, 0.12),
            (d, 12, -0.15),
            (e, 1, 0.25),
        ]);
        let actions: Vec<u16> = policy.iter().map(|&(act, _)| act).collect();
        assert_eq!(actions, vec![a.action(), b.action(), c.action()]);
        let sum: f32 = policy.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((policy[0].1 - 450.0 / 585.0).abs() < 1e-6);
    }
}
