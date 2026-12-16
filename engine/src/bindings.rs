mod train_data;
use crate::inference::dispatcher::{Dispatcher, Response};
use crate::{
    Engine,
    config::{Config, Mode},
    inference::{ExpandedInferenceBatch, InferenceBatchResponse},
    position::*,
    sample::TrainingBatch,
};
use numpy::{IntoPyArray, PyArray1, PyArray4, PyArrayMethods, PyReadonlyArray1, PyReadwriteArray4};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use std::sync::{Arc, Mutex, Weak, mpsc::SyncSender};
use train_data::PyTrainData;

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
        packed_to_state(encoded, state).map_err(PyValueError::new_err)?;
    }
    Ok(())
}

fn runtime(error: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

fn json_input<T: serde::de::DeserializeOwned>(obj: &Bound<'_, PyAny>) -> PyResult<T> {
    let json: String = obj
        .py()
        .import("json")?
        .call_method1("dumps", (obj,))?
        .extract()?;
    serde_json::from_str(&json).map_err(|e| PyValueError::new_err(e.to_string()))
}

struct GameSession {
    engine: Engine,
    dispatcher: Mutex<Option<Dispatcher>>,
}

impl GameSession {
    fn start(config: Config) -> PyResult<Self> {
        let dispatcher = matches!(config.mode, Mode::Selfplay { .. })
            .then(Dispatcher::start)
            .transpose()
            .map_err(runtime)?;
        Ok(Self {
            engine: Engine::start(config).map_err(runtime)?,
            dispatcher: Mutex::new(dispatcher),
        })
    }

    fn finish_dispatcher(&self) -> anyhow::Result<()> {
        if let Some(dispatcher) = self.dispatcher.lock().unwrap().take() {
            dispatcher.finish()?;
        }
        Ok(())
    }
}

impl Drop for GameSession {
    fn drop(&mut self) {
        let _ = self.finish_dispatcher();
    }
}

impl GameSession {
    fn moves_played(&self) -> u64 {
        self.engine.moves_played()
    }

    fn next_inference_batch(&self, py: Python<'_>) -> PyResult<Option<PyBatch>> {
        let Some(ExpandedInferenceBatch {
            response: batch,
            states,
            actions,
        }) = py.detach(|| self.engine.next_batch())
        else {
            return Ok(None);
        };
        let n = batch.size();
        Ok(Some(PyBatch {
            model_id: batch.model_id,
            states: states
                .into_pyarray(py)
                .reshape([n, CHANNELS, HEIGHT, WIDTH])?
                .unbind(),
            action_ids: actions.into_pyarray(py).unbind(),
            action_offsets: batch.offsets.clone().into_pyarray(py).unbind(),
            batch: Some(batch),
            // Python 可能在 stop() 后仍持有批次，不能让它阻止分发线程退出。
            sender: self
                .dispatcher
                .lock()
                .unwrap()
                .as_ref()
                .map(|d| Arc::downgrade(&d.sender)),
        }))
    }

    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let result = self.engine.stop();
            self.finish_dispatcher()?;
            result
        })
        .map_err(runtime)
    }
}

#[pyclass(name = "Evaluation", frozen)]
struct PyEvaluation(GameSession);

#[pymethods]
impl PyEvaluation {
    #[new]
    fn new(config: &Bound<'_, PyAny>) -> PyResult<Self> {
        let config: Config = json_input(config)?;
        if matches!(config.mode, Mode::Selfplay { .. }) {
            return Err(PyValueError::new_err("use TrainData for selfplay"));
        }
        GameSession::start(config).map(Self)
    }

    fn next_inference_batch(&self, py: Python<'_>) -> PyResult<Option<PyBatch>> {
        self.0.next_inference_batch(py)
    }

    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        self.0.stop(py)
    }

    fn result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let data = py.detach(|| self.0.engine.result()).map_err(runtime)?;
        let json =
            serde_json::to_string(&data).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        py.import("json")?.call_method1("loads", (json,))
    }
}

#[pyclass(name = "InferenceBatch")]
struct PyBatch {
    #[pyo3(get)]
    model_id: u8,
    #[pyo3(get)]
    states: Py<PyArray4<i8>>,
    #[pyo3(get)]
    action_offsets: Py<PyArray1<u32>>,
    #[pyo3(get)]
    action_ids: Py<PyArray1<u16>>,
    batch: Option<InferenceBatchResponse>,
    sender: Option<Weak<SyncSender<Response>>>,
}

#[pymethods]
impl PyBatch {
    fn complete(
        &mut self,
        values: PyReadonlyArray1<'_, f32>,
        probabilities: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<()> {
        let values = values.as_slice()?;
        let probabilities = probabilities.as_slice()?;
        let batch = self
            .batch
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("batch already completed"))?;
        batch
            .check_response(values, probabilities)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let batch = self.batch.take().unwrap();
        let Some(sender) = &self.sender else {
            return batch.complete(values, probabilities).map_err(runtime);
        };
        // stop() 取消了等待结果的搜索，允许正在推理的最后一批正常返回。
        let Some(sender) = sender.upgrade() else {
            return Ok(());
        };
        sender
            .send((batch, values.to_vec(), probabilities.to_vec()))
            .map_err(|_| PyRuntimeError::new_err("response thread stopped"))
    }
}

#[pyfunction(name="replay_positions",signature=(cases,supervised=false))]
fn replay<'py>(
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
#[pyo3(signature=(samples, flips=None))]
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
    arrays(py, batch)
}

fn arrays(py: Python<'_>, batch: TrainingBatch) -> PyResult<Bound<'_, pyo3::types::PyTuple>> {
    use crate::constants::ACTION_SPACE_SIZE;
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

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEvaluation>()?;
    module.add_class::<PyTrainData>()?;
    module.add_function(wrap_pyfunction!(unpack_samples, module)?)?;
    module.add_class::<PyBatch>()?;
    module.add_function(wrap_pyfunction!(decode_states, module)?)?;
    module.add_function(wrap_pyfunction!(replay, module)?)?;
    Ok(())
}
