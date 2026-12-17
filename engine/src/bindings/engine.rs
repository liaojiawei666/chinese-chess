use std::sync::Mutex;

use numpy::{IntoPyArray, PyArray1, PyArray4, PyArrayMethods, PyReadonlyArray1};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict},
};

use super::{json_input, runtime};
use crate::{
    SelfplayEngine,
    config::SelfplayConfig,
    inference::{BatchResponder, InferenceBatch},
    position::{CHANNELS, HEIGHT, WIDTH},
};

#[pyclass(name = "Batch")]
pub(crate) struct PyBatch {
    #[pyo3(get)]
    states: Py<PyArray4<i8>>,
    #[pyo3(get)]
    action_ids: Py<PyArray1<u16>>,
    #[pyo3(get)]
    action_offsets: Py<PyArray1<u32>>,
    responder: Mutex<Option<BatchResponder>>,
}

impl PyBatch {
    fn from_native(py: Python<'_>, batch: InferenceBatch) -> PyResult<Self> {
        let n = batch.response.size();
        Ok(Self {
            states: batch
                .states
                .into_pyarray(py)
                .reshape([n, CHANNELS, HEIGHT, WIDTH])?
                .unbind(),
            action_ids: batch.actions.into_pyarray(py).unbind(),
            action_offsets: batch.response.offsets.clone().into_pyarray(py).unbind(),
            responder: Mutex::new(Some(batch.response)),
        })
    }
}

#[pymethods]
impl PyBatch {
    fn complete(
        &self,
        values: PyReadonlyArray1<'_, f32>,
        probabilities: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<()> {
        let values = values
            .as_slice()
            .map_err(|_| PyValueError::new_err("values must be contiguous"))?;
        let probabilities = probabilities
            .as_slice()
            .map_err(|_| PyValueError::new_err("probabilities must be contiguous"))?;

        let mut guard = self.responder.lock().unwrap();
        let responder = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("inference batch already completed"))?;
        if values.len() != responder.size() || probabilities.len() != responder.action_count() {
            return Err(PyValueError::new_err("invalid inference response length"));
        }
        let responder = guard.take().unwrap();
        responder
            .complete(values, probabilities)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pyclass(name = "Selfplay")]
pub(crate) struct PySelfplay {
    engine: SelfplayEngine,
}

#[pymethods]
impl PySelfplay {
    #[new]
    fn new(config: &Bound<'_, PyAny>) -> PyResult<Self> {
        let config: SelfplayConfig = json_input(config)?;
        let engine = SelfplayEngine::start(config).map_err(runtime)?;
        Ok(Self { engine })
    }

    fn next_inference_batch(&self, py: Python<'_>) -> PyResult<Option<PyBatch>> {
        let Some(batch) = py.detach(|| self.engine.next_batch()) else {
            return Ok(None);
        };
        PyBatch::from_native(py, batch).map(Some)
    }

    fn try_samples<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let frame = py.detach(|| self.engine.try_samples()).map_err(runtime)?;
        Ok(frame.map(|bytes| PyBytes::new(py, &bytes)))
    }

    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.engine.stop()).map_err(runtime)
    }

    #[getter]
    fn games_played(&self) -> u64 {
        self.engine.games_played()
    }

    #[getter]
    fn moves_played(&self) -> u64 {
        self.engine.moves_played()
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.engine.stats();
        let dict = PyDict::new(py);
        dict.set_item("games", s.games)?;
        dict.set_item("moves", s.moves)?;
        dict.set_item("finished_moves", s.finished_moves)?;
        dict.set_item("red_wins", s.red_wins)?;
        dict.set_item("black_wins", s.black_wins)?;
        dict.set_item("draws", s.draws)?;
        Ok(dict)
    }
}
