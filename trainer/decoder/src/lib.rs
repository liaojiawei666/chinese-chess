use numpy::{PyReadonlyArray1, PyReadwriteArray4};
use pyo3::{exceptions::PyValueError, prelude::*};

const HEIGHT: usize = 10;
const WIDTH: usize = 9;
const SQUARES: usize = HEIGHT * WIDTH;
const HISTORY: usize = 7;
const CHANNELS: usize = HISTORY + 2;
const STATE_BYTES: usize = SQUARES + 3 + (HISTORY - 1) * 3;

fn decode_state(encoded: &[u8], state: &mut [i8]) -> PyResult<()> {
    let history_moves = usize::from(encoded[SQUARES + 2]);
    if history_moves >= HISTORY {
        return Err(PyValueError::new_err("invalid history length"));
    }

    for (piece, &encoded_piece) in state[..SQUARES].iter_mut().zip(encoded) {
        *piece = encoded_piece as i8;
    }

    for step in 0..history_moves {
        let record = SQUARES + 3 + step * 3;
        let action = usize::from(u16::from_le_bytes([encoded[record], encoded[record + 1]]));
        let from = action / SQUARES;
        let to = action % SQUARES;
        if from >= SQUARES {
            return Err(PyValueError::new_err("invalid history action"));
        }

        let current = step * SQUARES;
        let previous = current + SQUARES;
        state.copy_within(current..previous, previous);
        state[previous + from] = state[current + to];
        state[previous + to] = encoded[record + 2] as i8;
    }

    state[(history_moves + 1) * SQUARES..HISTORY * SQUARES].fill(0);
    let side_to_move = if encoded[SQUARES] == 0 { 1 } else { -1 };
    state[HISTORY * SQUARES..(HISTORY + 1) * SQUARES].fill(side_to_move);
    state[(HISTORY + 1) * SQUARES..].fill(encoded[SQUARES + 1] as i8);
    Ok(())
}

#[pyfunction]
fn decode_states(
    encoded: PyReadonlyArray1<'_, u8>,
    mut states: PyReadwriteArray4<'_, i8>,
) -> PyResult<()> {
    let encoded = encoded.as_slice()?;
    let output = states.as_array();
    let (batch_size, channels, height, width) = output.dim();
    if !output.is_standard_layout() {
        return Err(PyValueError::new_err(
            "inference states must be C-contiguous",
        ));
    }
    if (channels, height, width) != (CHANNELS, HEIGHT, WIDTH)
        || encoded.len() != batch_size * STATE_BYTES
    {
        return Err(PyValueError::new_err(
            "inference state shape or length mismatch",
        ));
    }
    let states = states.as_slice_mut()?;
    for (encoded, state) in encoded
        .chunks_exact(STATE_BYTES)
        .zip(states.chunks_exact_mut(CHANNELS * SQUARES))
    {
        decode_state(encoded, state)?;
    }
    Ok(())
}

#[pymodule]
fn chess_decode(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(decode_states, module)?)?;
    Ok(())
}
