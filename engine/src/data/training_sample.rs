use super::ModelInput;
use crate::rule::GameStatus;
use bytes::BufMut;

pub struct TrainingSample {
    /// 落子前的棋局、最近走法和全部合法动作，格式与推理请求一致。
    pub input: ModelInput,
    /// 由选招权重归一化得到的 `(动作编号, 目标概率)`。
    pub policy: Vec<(u16, f32)>,
    /// 从样本行棋方视角记录的终局结果，胜为 `1`、负为 `-1`、和为 `0`。
    pub value: f32,
}

impl TrainingSample {
    pub fn new(input: ModelInput, policy: Vec<(u16, f32)>) -> Self {
        Self {
            input,
            policy,
            value: 0.0,
        }
    }

    pub fn set_result(&mut self, status: GameStatus) {
        self.value = match status {
            GameStatus::Win { winner, .. } if winner == self.input.position.side_to_move() => 1.0,
            GameStatus::Win { .. } => -1.0,
            GameStatus::Draw { .. } => 0.0,
            GameStatus::Ongoing => unreachable!("game still ongoing"),
        };
    }

    /// 单条样本依次写入局面、稀疏策略和终局价值。
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = self.input.to_bytes();
        bytes.reserve(self.policy.len() * 6 + 4);
        for &(action, probability) in &self.policy {
            bytes.put_u16_le(action);
            bytes.put_f32_le(probability);
        }
        bytes.put_f32_le(self.value);
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::TrainingBatch;
    use crate::rule::{Board, Move};

    #[test]
    fn individual_samples_round_trip() {
        let mut rows = Vec::new();
        for policy in [vec![(9, 1.0)], vec![(9, 0.25), (18, 0.75)]] {
            let board = Board::from_fen("4k4/9/9/9/4P4/9/9/9/9/4K4 w").unwrap();
            let input = ModelInput::new(
                &board,
                std::iter::empty(),
                &[
                    Move::from_action(9).unwrap(),
                    Move::from_action(18).unwrap(),
                ],
            );
            rows.push(
                TrainingSample {
                    input,
                    policy,
                    value: -1.0,
                }
                .to_bytes(),
            );
        }
        assert_eq!(rows[0].len(), 127);
        assert_eq!(rows[1].len(), 133);
        let unpacked = TrainingBatch::unpack(&rows, &[false; 2]).unwrap();
        assert_eq!(unpacked.values, [2, 2]);
        assert!(unpacked.legal[0][18]);
        assert_eq!(unpacked.policy[0][18], 0.);
        assert_eq!(unpacked.policy[1][18], 0.75);
        assert!(TrainingBatch::unpack(&[rows[0][..126].to_vec()], &[false]).is_err());
    }
}
