use super::{POSITION_BYTES, Position};
use crate::{
    constants::ACTION_SPACE_SIZE,
    rule::{Board, Move, Piece},
};
use anyhow::{Result, ensure};
use bytes::{Buf, BufMut};

#[derive(Debug, PartialEq, Eq)]
pub struct ModelInput {
    pub position: Position,
    /// 动作顺序与模型返回的策略概率一一对应。
    pub legal_actions: Vec<u16>,
}

pub struct ModelOutput {
    /// 当前行棋方的预期结果，范围为 [-1, 1]。
    pub value: f32,
    /// 各合法走法的策略概率，长度和顺序与请求中的 `ModelInput::legal_actions` 一致。
    pub legal_action_prob: Vec<f32>,
}

impl ModelInput {
    pub fn new(
        board: &Board,
        recent_moves: impl Iterator<Item = (Move, Option<Piece>)>,
        legal_moves: &[Move],
    ) -> Self {
        Self {
            position: Position::new(board, recent_moves),
            legal_actions: legal_moves.iter().map(|mv| mv.action()).collect(),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(POSITION_BYTES + 2 + 2 * self.legal_actions.len());
        bytes.extend_from_slice(self.position.as_bytes());
        bytes.put_u16_le(u16::try_from(self.legal_actions.len()).expect("too many legal actions"));
        for &action in &self.legal_actions {
            bytes.put_u16_le(action);
        }
        bytes
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (input, tail) = Self::decode_prefix(bytes)?;
        ensure!(tail.is_empty(), "trailing model input data");
        Ok(input)
    }

    /// 训练样本在输入之后还包含策略和值，返回未消费的部分。
    pub(super) fn decode_prefix(mut bytes: &[u8]) -> Result<(Self, &[u8])> {
        ensure!(bytes.len() >= POSITION_BYTES + 2, "truncated model input");
        let position = Position::from_bytes(&bytes[..POSITION_BYTES])?;
        bytes.advance(POSITION_BYTES);
        let count = usize::from(bytes.get_u16_le());
        ensure!(bytes.len() >= count * 2, "truncated legal actions");
        let mut legal_actions = Vec::with_capacity(count);
        for _ in 0..count {
            let id = bytes.get_u16_le();
            ensure!(usize::from(id) < ACTION_SPACE_SIZE, "invalid legal action");
            legal_actions.push(id);
        }
        Ok((
            Self {
                position,
                legal_actions,
            },
            bytes,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::{HISTORY, SQUARES},
        rule::{Color, Square},
    };

    #[test]
    fn capture_round_trip_preserves_bytes_and_restores_previous_board() {
        let before = Board::from_fen("4k4/9/9/p8/R3P4/9/9/9/9/4K4 w").unwrap();
        let after = Board::from_fen("4k4/9/9/R8/4P4/9/9/9/9/4K4 b").unwrap();
        let to = Square::new(0, 3);
        let mv = Move::new(Square::new(0, 4), to);
        let history = std::iter::once((mv, before.get_piece_at(to)));
        let reply = Move::new(Square::new(4, 0), Square::new(5, 0));
        let input = ModelInput::new(&after, history, &[reply]);
        let bytes = input.to_bytes();
        assert_eq!(POSITION_BYTES, 111);
        assert_eq!(&bytes[90..96], &[1, 0, 1, 195, 12, 14]);
        assert_eq!(&bytes[111..], &[1, 0, 109, 1]);
        let decoded = ModelInput::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, input);
        assert_eq!(decoded.position.side_to_move(), Color::Black);
        let state = decoded.position.to_state();
        let (planes, _) = state.as_chunks::<SQUARES>();
        assert_eq!(
            planes[0].map(|v| v as u8),
            after.get_piece_index_board().as_flattened()
        );
        assert_eq!(
            planes[1].map(|v| v as u8),
            before.get_piece_index_board().as_flattened()
        );
        assert!(planes[2..HISTORY].iter().flatten().all(|&v| v == 0));
        assert_eq!(planes[HISTORY], [1; SQUARES]);
    }

    #[test]
    fn rejects_invalid_history_and_truncated_or_extra_actions() {
        let input = ModelInput::new(&Board::start_pos(), std::iter::empty(), &[]);
        let mut bytes = input.to_bytes();
        assert!(ModelInput::from_bytes(&bytes[..POSITION_BYTES]).is_err());
        bytes.push(0);
        assert!(ModelInput::from_bytes(&bytes).is_err());
        bytes[POSITION_BYTES] = 1;
        assert!(ModelInput::from_bytes(&bytes).is_err());
        bytes[92] = 1;
        bytes[93..95].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(Position::from_bytes(&bytes[..POSITION_BYTES]).is_err());
    }
}
