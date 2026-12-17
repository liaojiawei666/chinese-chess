mod engine;
mod replay;

use numpy::{IntoPyArray, PyArrayMethods};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};

use crate::{
    constants::ACTION_SPACE_SIZE,
    position::{CHANNELS, HEIGHT, Puzzle, ReplayMode, WIDTH, replay_positions},
    sample::TrainingBatch,
};

pub(crate) fn runtime(error: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

pub(crate) fn json_input<T: serde::de::DeserializeOwned>(obj: &Bound<'_, PyAny>) -> PyResult<T> {
    let text: String = obj
        .py()
        .import("json")?
        .call_method1("dumps", (obj,))?
        .extract()?;
    serde_json::from_str(&text).map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(crate) fn batch_to_numpy(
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

#[pyfunction(name = "replay_positions", signature = (cases, supervised = false))]
fn py_replay_positions<'py>(
    py: Python<'py>,
    cases: &Bound<'py, PyAny>,
    supervised: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let cases: Vec<Puzzle> = json_input(cases)?;
    let mode = if supervised {
        ReplayMode::Supervised
    } else {
        ReplayMode::Policy
    };
    let bytes = py
        .detach(|| replay_positions(&cases, mode))
        .map_err(runtime)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
#[pyo3(signature = (samples, flips = None))]
fn unpack_samples<'py>(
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

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<engine::PySelfplay>()?;
    module.add_class::<replay::PyReplayBuffer>()?;
    module.add_function(wrap_pyfunction!(py_replay_positions, module)?)?;
    module.add_function(wrap_pyfunction!(unpack_samples, module)?)?;
    Ok(())
}
