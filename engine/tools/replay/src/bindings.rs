use super::{Puzzle, ReplayMode, replay_positions};
use engine::bindings::{json_input, runtime};
use pyo3::{prelude::*, types::PyBytes};

#[pymodule]
fn chess_replay(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_replay_positions, module)?)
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
