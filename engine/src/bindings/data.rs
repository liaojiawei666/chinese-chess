use crate::{
    constants::ACTION_SPACE_SIZE,
    data::{CHANNELS, HEIGHT, TrainingBatch, WIDTH},
};
use numpy::{IntoPyArray, PyArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

fn batch_to_numpy(
    py: Python<'_>,
    batch: TrainingBatch,
) -> PyResult<Bound<'_, pyo3::types::PyTuple>> {
    let TrainingBatch {
        states,
        legal,
        policy,
        values,
    } = batch;
    let n = values.len();
    (
        states
            .into_flattened()
            .into_pyarray(py)
            .reshape([n, CHANNELS, HEIGHT, WIDTH])?,
        legal
            .into_flattened()
            .into_pyarray(py)
            .reshape([n, ACTION_SPACE_SIZE])?,
        policy
            .into_flattened()
            .into_pyarray(py)
            .reshape([n, ACTION_SPACE_SIZE])?,
        values.into_pyarray(py),
    )
        .into_pyobject(py)
}

#[pyfunction]
#[pyo3(signature = (samples, flips = None))]
pub(super) fn unpack_samples<'py>(
    py: Python<'py>,
    samples: Vec<pyo3::buffer::PyBuffer<u8>>,
    flips: Option<Vec<bool>>,
) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    let flips = flips.unwrap_or_else(|| vec![false; samples.len()]);
    let rows = samples
        .iter()
        .map(|s| s.to_vec(py))
        .collect::<PyResult<Vec<_>>>()?;
    let batch = py
        .detach(move || TrainingBatch::unpack(&rows, &flips))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    batch_to_numpy(py, batch)
}
