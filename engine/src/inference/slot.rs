use super::buffer::{Slot, SlotId};
use crate::data::{ModelInput, ModelOutput, Position, SQUARES, State};
use anyhow::{Context, Result, ensure};

const MAX_MOVES: usize = 16 * (SQUARES - 1);
const STATE_SIZE: usize = size_of::<State>();

#[derive(Clone, Copy)]
pub(super) struct ActionCount(pub usize);

/// 输入布局依次为局面特征、连续的合法动作编号、每个局面的动作数。
pub(super) struct InputSlot {
    slot: Slot,
    max_batch_size: usize,
    position_count: usize,
    total_action_count: usize,
}

impl InputSlot {
    pub const ALIGNMENT: usize = align_of::<u16>();

    pub fn size_bytes(max_batch_size: usize) -> Result<usize> {
        max_batch_size
            .checked_mul(STATE_SIZE + 2 * (MAX_MOVES + 1))
            .context("input stride overflow")
    }

    pub fn new(slot: Slot, max_batch_size: usize) -> Self {
        Self {
            slot,
            max_batch_size,
            position_count: 0,
            total_action_count: 0,
        }
    }

    pub fn id(&self) -> SlotId {
        self.slot.id()
    }
    pub fn position_count(&self) -> usize {
        self.position_count
    }
    pub fn total_action_count(&self) -> usize {
        self.total_action_count
    }
    pub fn is_full(&self) -> bool {
        self.position_count == self.max_batch_size
    }

    pub fn push(&mut self, input: &ModelInput) -> Result<()> {
        ensure!(!self.is_full(), "batch is full");
        let count = input.legal_actions.len();
        ensure!(count <= MAX_MOVES, "too many legal moves");

        self.push_state(&input.position);
        self.push_legal_actions(&input.legal_actions);

        self.position_count += 1;
        self.total_action_count += count;
        Ok(())
    }

    fn push_state(&mut self, position: &Position) {
        let start = self.position_count * STATE_SIZE;
        self.slot.as_mut_slice()[start..start + STATE_SIZE]
            .copy_from_slice(bytemuck::cast_slice(&position.to_state()));
    }

    fn push_legal_actions(&mut self, legal_actions: &[u16]) {
        let moves = &mut self.slot.as_mut_slice()[self.max_batch_size * STATE_SIZE..];
        let (actions, counts) = bytemuck::cast_slice_mut::<u8, u16>(moves)
            .split_at_mut(self.max_batch_size * MAX_MOVES);
        let end = self.total_action_count + legal_actions.len();
        actions[self.total_action_count..end].copy_from_slice(legal_actions);
        counts[self.position_count] = legal_actions.len() as u16;
    }
}

/// 输出布局依次为每个局面的估值和按请求顺序拼接的策略概率。
pub(super) struct OutputSlot {
    slot: Slot,
    max_batch_size: usize,
}

impl OutputSlot {
    pub const ALIGNMENT: usize = align_of::<f32>();

    pub fn size_bytes(max_batch_size: usize) -> Result<usize> {
        max_batch_size
            .checked_mul(4 * (MAX_MOVES + 1))
            .context("output stride overflow")
    }

    pub fn new(slot: Slot, max_batch_size: usize) -> Self {
        Self {
            slot,
            max_batch_size,
        }
    }
    pub fn id(&self) -> SlotId {
        self.slot.id()
    }

    pub fn reader(&self, position_count: usize, total_action_count: usize) -> OutputReader<'_> {
        let (values, probs) =
            bytemuck::cast_slice::<u8, f32>(self.slot.as_slice()).split_at(self.max_batch_size);
        OutputReader {
            values: &values[..position_count],
            probs: &probs[..total_action_count],
        }
    }
}

/// 仅遍历本批有效数据。每次读取同时消费一个估值和对应数量的概率。
pub(super) struct OutputReader<'a> {
    values: &'a [f32],
    probs: &'a [f32],
}

impl OutputReader<'_> {
    pub fn next(&mut self, ActionCount(count): ActionCount) -> Result<ModelOutput> {
        let (&value, values) = self.values.split_first().context("no remaining output")?;
        let (policy, probs) = self
            .probs
            .split_at_checked(count)
            .context("invalid output action count")?;
        self.values = values;
        self.probs = probs;
        Ok(ModelOutput {
            value,
            legal_action_prob: policy.to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        inference::buffer::Buffer,
        rule::{Board, Move},
    };
    use std::sync::Arc;

    #[test]
    fn input_layout_uses_capacity_and_packs_actions_contiguously() {
        let size = InputSlot::size_bytes(3).unwrap();
        let mut storage = vec![0u16; size / 2];
        // SAFETY: 槽位独占测试内存，测试结束前释放。
        let buffer = Arc::new(
            unsafe {
                Buffer::new(
                    bytemuck::cast_slice_mut(&mut storage),
                    size,
                    1,
                    InputSlot::ALIGNMENT,
                )
            }
            .unwrap(),
        );
        let mut slot = InputSlot::new(buffer.acquire_blocking().unwrap(), 3);
        let moves = [
            Move::from_action(9).unwrap(),
            Move::from_action(18).unwrap(),
        ];
        let board = Board::start_pos();
        let first = ModelInput::new(&board, std::iter::empty(), &moves);
        slot.push(&first).unwrap();
        slot.push(&ModelInput::new(&board, std::iter::empty(), &moves[1..]))
            .unwrap();
        assert_eq!(slot.position_count(), 2);
        assert_eq!(slot.total_action_count(), 3);
        let (states, moves) = slot.slot.as_slice().split_at(3 * STATE_SIZE);
        assert_eq!(
            &states[..STATE_SIZE],
            bytemuck::cast_slice::<i8, u8>(&first.position.to_state())
        );
        let (actions, counts) = bytemuck::cast_slice::<u8, u16>(moves).split_at(3 * MAX_MOVES);
        assert_eq!(&actions[..3], &[9, 18, 18]);
        assert_eq!(counts, &[2, 1, 0]);
        slot.push(&first).unwrap();
        assert!(slot.is_full());
        assert!(slot.push(&first).is_err());
    }

    #[test]
    fn reader_skips_padding_and_only_advances_on_success() {
        let size = OutputSlot::size_bytes(3).unwrap();
        let mut storage = vec![0f32; size / 4];
        storage[..6].copy_from_slice(&[0.4, -0.5, 99., 0.3, 0.7, 1.]);
        // SAFETY: 测试内存已初始化，槽位持有期间无外部访问。
        let buffer = Arc::new(
            unsafe {
                Buffer::new(
                    bytemuck::cast_slice_mut(&mut storage),
                    size,
                    1,
                    OutputSlot::ALIGNMENT,
                )
            }
            .unwrap(),
        );
        let slot = OutputSlot::new(buffer.acquire_blocking().unwrap(), 3);
        let mut reader = slot.reader(2, 3);
        assert!(reader.next(ActionCount(4)).is_err());
        let first = reader.next(ActionCount(2)).unwrap();
        assert_eq!(first.value, 0.4);
        assert_eq!(first.legal_action_prob, [0.3, 0.7]);
        let second = reader.next(ActionCount(1)).unwrap();
        assert_eq!(second.value, -0.5);
        assert_eq!(second.legal_action_prob, [1.]);
        assert!(reader.next(ActionCount(0)).is_err());
    }
}
