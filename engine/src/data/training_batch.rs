use crate::{
    constants::ACTION_SPACE_SIZE,
    data::{CHANNELS, ModelInput, SQUARES, State, WIDTH},
};

pub struct TrainingBatch {
    pub states: Vec<State>,
    pub legal: Vec<[bool; ACTION_SPACE_SIZE]>,
    pub policy: Vec<[f32; ACTION_SPACE_SIZE]>,
    pub values: Vec<i64>,
}

impl TrainingBatch {
    pub fn unpack(rows: &[impl AsRef<[u8]>], flips: &[bool]) -> anyhow::Result<Self> {
        let n = rows.len();
        anyhow::ensure!(flips.len() == n, "invalid mirror mask");
        let mut states = vec![[0; CHANNELS * SQUARES]; n];
        let mut legal = vec![[false; ACTION_SPACE_SIZE]; n];
        let mut policy = vec![[0.; ACTION_SPACE_SIZE]; n];
        let mut values = Vec::with_capacity(n);
        for (i, row) in rows.iter().enumerate() {
            values.push(unpack_sample(
                row.as_ref(),
                flips[i],
                &mut states[i],
                &mut legal[i],
                &mut policy[i],
            )?);
        }
        Ok(Self {
            states,
            legal,
            policy,
            values,
        })
    }
}

/// 每条样本独立编码，无长度前缀。保留未访问的合法着，策略概率填零。
fn unpack_sample(
    data: &[u8],
    mirror: bool,
    state: &mut State,
    legal: &mut [bool; ACTION_SPACE_SIZE],
    policy: &mut [f32; ACTION_SPACE_SIZE],
) -> anyhow::Result<i64> {
    use anyhow::ensure;
    use bytes::Buf;
    let (input, mut data) = ModelInput::decode_prefix(data)?;
    ensure!(
        data.len() >= 4 && (data.len() - 4).is_multiple_of(6),
        "invalid policy length"
    );
    *state = input.position.to_state();
    if mirror {
        for rank in state.chunks_exact_mut(WIDTH) {
            rank.reverse();
        }
    }
    let action = |id: u16| {
        let id = usize::from(id);
        let flip = |sq: usize| sq / WIDTH * WIDTH + (WIDTH - 1 - sq % WIDTH);
        if mirror {
            flip(id / SQUARES) * SQUARES + flip(id % SQUARES)
        } else {
            id
        }
    };
    for id in input.legal_actions {
        legal[action(id)] = true;
    }
    while data.len() > 4 {
        let id = action(data.get_u16_le());
        ensure!(
            id < policy.len() && legal.get(id) == Some(&true),
            "invalid policy action"
        );
        policy[id] = data.get_f32_le();
    }
    let value = data.get_f32_le();
    ensure!(matches!(value, -1.0 | 0.0 | 1.0), "invalid game result");
    Ok(1 - value as i64)
}
