use super::{EvalConfig, EvalEngine};
use engine::bindings::{inference::Buffers, json_input, runtime};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::sync::Arc;

// 两个端口共享同一生命周期。先停止对局线程，再释放所有槽位。
struct Session {
    engine: EvalEngine,
    buffers: Vec<Buffers>,
}

#[pyclass(name = "Eval")]
struct PyEval {
    session: Arc<Session>,
    index: usize,
}

#[pymethods]
impl PyEval {
    #[new]
    #[pyo3(signature=(config, input_buffer, output_buffer, opponent=None))]
    fn new(
        config: &Bound<'_, PyAny>,
        input_buffer: &Bound<'_, PyAny>,
        output_buffer: &Bound<'_, PyAny>,
        opponent: Option<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
    ) -> PyResult<Self> {
        let config: EvalConfig = json_input(config)?;
        let mut buffers = vec![Buffers::new(
            input_buffer,
            output_buffer,
            &config.inference,
        )?];
        if let Some((input, output)) = opponent {
            buffers.push(Buffers::new(&input, &output, &config.inference)?);
        }
        let memory: Vec<_> = buffers.iter().map(Buffers::memory).collect();
        if let [(a, b), (c, d)] = memory.as_slice() {
            for &x in [a, b] {
                for &y in [c, d] {
                    let start = x.cast::<u8>().addr();
                    let other = y.cast::<u8>().addr();
                    if start < other + y.len() && other < start + x.len() {
                        return Err(PyValueError::new_err("model buffers overlap"));
                    }
                }
            }
        }
        // SAFETY: Session 保活所有独立缓冲区，Python 仅在取得槽位时访问。
        let engine = unsafe { EvalEngine::start(config, &memory) }.map_err(runtime)?;
        Ok(Self {
            session: Arc::new(Session { engine, buffers }),
            index: 0,
        })
    }

    fn opponent(&self) -> PyResult<Self> {
        if self.session.buffers.len() != 2 {
            return Err(PyValueError::new_err("no second model"));
        }
        Ok(Self {
            session: self.session.clone(),
            index: 1,
        })
    }

    fn next_infer_input_batch(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.session.buffers[self.index]
            .next_infer_input_batch(self.session.engine.inference(self.index), py)
    }
    fn acquire_output(&self, py: Python<'_>, batch_id: u64) -> PyResult<Option<Py<PyAny>>> {
        self.session.buffers[self.index].acquire_output(
            self.session.engine.inference(self.index),
            py,
            batch_id,
            || {
                let _ = self.stop(py);
            },
        )
    }
    fn release_input(&self, batch_id: u64) -> PyResult<()> {
        self.session.buffers[self.index]
            .release_input(self.session.engine.inference(self.index), batch_id)
    }
    fn submit_output(&self, py: Python<'_>, batch_id: u64) -> PyResult<()> {
        self.session.buffers[self.index].submit_output(
            self.session.engine.inference(self.index),
            py,
            batch_id,
        )
    }
    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.session.engine.stop()).map_err(runtime)
    }
    fn result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let games = py
            .detach(|| self.session.engine.result())
            .map_err(runtime)?;
        let text =
            serde_json::to_string(&games).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        py.import("json")?.call_method1("loads", (text,))
    }
}

#[pyo3::pymodule]
fn chess_eval(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEval>()
}
