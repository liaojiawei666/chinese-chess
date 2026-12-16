use super::{GameSession, PyBatch, arrays, json_input, runtime};
use crate::{
    config::{Config, Mode},
    train_data::{Mix, TrainData},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use std::sync::Mutex;

#[pyclass(name = "TrainData")]
pub(super) struct PyTrainData {
    training: Mutex<TrainData>,
    session: Option<GameSession>,
}

#[pymethods]
impl PyTrainData {
    #[new]
    #[pyo3(signature=(capacity, min_size, batch_size, reuse_ratio, mirror_probability, max_samples, supervised=None, *, mix=None))]
    fn new(
        capacity: usize,
        min_size: usize,
        batch_size: usize,
        reuse_ratio: f64,
        mirror_probability: f64,
        max_samples: u64,
        supervised: Option<std::path::PathBuf>,
        mix: Option<(f64, f64, u64)>,
    ) -> PyResult<Self> {
        let (initial, stable, transition) = mix.unwrap_or((1., 1., 1));
        let schedule = Mix {
            initial,
            stable,
            transition,
        };
        TrainData::new(
            capacity,
            min_size,
            batch_size,
            reuse_ratio,
            mirror_probability,
            max_samples,
            supervised.map(|path| (path, schedule)),
        )
        .map(|state| Self {
            training: Mutex::new(state),
            session: None,
        })
        .map_err(runtime)
    }

    fn exclude_positions(&self, keys: Vec<Vec<u8>>) -> PyResult<()> {
        self.training
            .lock()
            .unwrap()
            .exclude_positions(keys)
            .map_err(runtime)
    }

    // 在恢复检查点后启动，推理线程只访问 session，不持有采样锁。
    fn start(&mut self, config: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.session.is_some() || !self.needs_selfplay() || self.finished() {
            return Err(PyRuntimeError::new_err("cannot start selfplay"));
        }
        let config: Config = json_input(config)?;
        if !matches!(config.mode, Mode::Selfplay { .. }) {
            return Err(PyValueError::new_err("expected selfplay configuration"));
        }
        self.session = Some(GameSession::start(config)?);
        Ok(())
    }

    fn next_inference_batch(&self, py: Python<'_>) -> PyResult<Option<PyBatch>> {
        self.session
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("selfplay not started"))?
            .next_inference_batch(py)
    }

    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        if let Some(session) = &self.session {
            session.stop(py)?;
        }
        Ok(())
    }

    #[getter]
    fn moves_played(&self) -> u64 {
        self.session.as_ref().map_or(0, |s| s.moves_played())
    }

    #[getter]
    fn received_samples(&self) -> u64 {
        self.training.lock().unwrap().received()
    }
    #[getter]
    fn sampled_samples(&self) -> u64 {
        self.training.lock().unwrap().sampled()
    }
    #[getter]
    fn session_games(&self) -> u64 {
        self.training.lock().unwrap().games
    }
    #[getter]
    fn needs_selfplay(&self) -> bool {
        self.training.lock().unwrap().needs_selfplay()
    }
    #[getter]
    fn selfplay_samples(&self) -> u64 {
        self.training.lock().unwrap().live_received()
    }
    #[getter]
    fn supervised_sampled(&self) -> u64 {
        self.training.lock().unwrap().teacher_sampled()
    }
    #[getter]
    fn supervised_ratio(&self) -> f64 {
        self.training.lock().unwrap().ratio()
    }
    #[getter]
    fn finished(&self) -> bool {
        self.training.lock().unwrap().finished()
    }
    fn __len__(&self) -> usize {
        self.training.lock().unwrap().size()
    }

    fn next_train_batch<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, pyo3::types::PyTuple>>> {
        py.detach(|| {
            self.training
                .lock()
                .unwrap()
                .next_batch(|| match &self.session {
                    Some(session) => session.engine.try_samples(),
                    None => Ok(None),
                })
        })
        .map_err(runtime)?
        .map(|batch| arrays(py, batch))
        .transpose()
    }

    fn snapshot<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &py.detach(|| self.training.lock().unwrap().snapshot()))
    }

    #[pyo3(signature=(data, *, reset_replay=false))]
    fn restore(&mut self, py: Python<'_>, data: &[u8], reset_replay: bool) -> PyResult<()> {
        if self.session.is_some() {
            return Err(PyRuntimeError::new_err("restore before starting selfplay"));
        }
        py.detach(|| self.training.lock().unwrap().restore(data, reset_replay))
            .map_err(runtime)
    }
}
