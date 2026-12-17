use std::sync::Mutex;

use bytes::Bytes;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::PyBytes,
};
use rand::Rng;

use super::{batch_to_numpy, runtime};
use crate::{replay_buffer::ReplayBuffer, sample::TrainingBatch};

#[pyclass(name = "ReplayBuffer")]
pub(crate) struct PyReplayBuffer {
    inner: Mutex<ReplayBuffer>,
}

#[pymethods]
impl PyReplayBuffer {
    #[new]
    fn new(capacity: usize) -> PyResult<Self> {
        let buffer = ReplayBuffer::new(capacity).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Mutex::new(buffer),
        })
    }

    fn __len__(&self) -> usize {
        self.inner.lock().unwrap().len()
    }

    #[getter]
    fn capacity(&self) -> usize {
        self.inner.lock().unwrap().capacity()
    }

    #[getter]
    fn received(&self) -> u64 {
        self.inner.lock().unwrap().received
    }

    #[getter]
    fn sampled(&self) -> u64 {
        self.inner.lock().unwrap().sampled
    }

    fn push_frame(&self, py: Python<'_>, frame: &[u8]) -> PyResult<usize> {
        let frame = Bytes::copy_from_slice(frame);
        py.detach(|| self.inner.lock().unwrap().push_frame(frame))
            .map_err(runtime)
    }

    #[pyo3(signature = (count, mirror_probability = 0.0))]
    fn sample<'py>(
        slf: PyRef<'py, Self>,
        count: usize,
        mirror_probability: f64,
    ) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        Self::sample_mixed(slf.py(), vec![(slf.into(), count)], mirror_probability)
    }

    #[staticmethod]
    #[pyo3(signature = (sources, mirror_probability = 0.0))]
    fn sample_mixed<'py>(
        py: Python<'py>,
        sources: Vec<(Py<PyReplayBuffer>, usize)>,
        mirror_probability: f64,
    ) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        if !(0.0..=1.0).contains(&mirror_probability) {
            return Err(PyValueError::new_err("invalid mirror probability"));
        }

        let mut rows = Vec::new();
        let mut rng = rand::rng();
        for (buffer, count) in &sources {
            if *count == 0 {
                continue;
            }
            let borrowed = buffer.borrow(py);
            let guard = borrowed.inner.lock().unwrap();
            rows.extend(guard.sample_rows(&mut rng, *count).map_err(runtime)?);
        }

        let flips: Vec<bool> = (0..rows.len())
            .map(|_| rng.random_bool(mirror_probability))
            .collect();
        let batch = py
            .detach(move || TrainingBatch::unpack(&rows, &flips))
            .map_err(runtime)?;

        for (buffer, count) in &sources {
            if *count > 0 {
                buffer.borrow(py).inner.lock().unwrap().record_sampled(*count as u64);
            }
        }
        batch_to_numpy(py, batch)
    }

    fn save<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes = py.detach(|| self.inner.lock().unwrap().save());
        PyBytes::new(py, &bytes)
    }

    fn restore(&self, py: Python<'_>, data: &[u8]) -> PyResult<()> {
        py.detach(|| self.inner.lock().unwrap().restore(data))
            .map_err(runtime)
    }
}
