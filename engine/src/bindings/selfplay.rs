use super::inference::Buffers;
use super::{json_input, runtime};
use crate::selfplay::{SelfplayConfig, SelfplayEngine};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict},
};

#[pyclass(name = "Selfplay")]
pub(crate) struct PySelfplay {
    // 字段按声明顺序析构。先停止引擎，再释放 Tensor 和导出的内存。
    engine: SelfplayEngine,
    buffers: Buffers,
}

#[pymethods]
impl PySelfplay {
    #[new]
    fn new(
        config: &Bound<'_, PyAny>,
        input_buffer: &Bound<'_, PyAny>,
        output_buffer: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let config: SelfplayConfig = json_input(config)?;
        let buffers = Buffers::new(input_buffer, output_buffer, &config.inference)?;
        let (input, output) = buffers.memory();
        // SAFETY: buffers 在 engine 之后析构，槽位在传输完成后归还。
        let engine = unsafe { SelfplayEngine::start(config, input, output) }.map_err(runtime)?;
        Ok(Self { engine, buffers })
    }

    fn next_infer_input_batch(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.buffers
            .next_infer_input_batch(self.engine.inference(), py)
            .inspect_err(|_| {
                let _ = py.detach(|| self.engine.stop());
            })
    }
    fn release_input(&self, batch_id: u64) -> PyResult<()> {
        self.buffers
            .release_input(self.engine.inference(), batch_id)
    }
    fn acquire_output(&self, py: Python<'_>, batch_id: u64) -> PyResult<Option<Py<PyAny>>> {
        self.buffers
            .acquire_output(self.engine.inference(), py, batch_id, || {
                let _ = py.detach(|| self.engine.stop());
            })
    }
    fn submit_output(&self, py: Python<'_>, batch_id: u64) -> PyResult<()> {
        self.buffers
            .submit_output(self.engine.inference(), py, batch_id)
    }

    fn try_samples<'py>(
        &self,
        py: Python<'py>,
        max_samples: usize,
    ) -> PyResult<Option<Vec<Bound<'py, PyBytes>>>> {
        let rows = py
            .detach(|| self.engine.try_samples(max_samples))
            .map_err(runtime)?;
        Ok(rows.map(|rows| rows.iter().map(|row| PyBytes::new(py, row)).collect()))
    }

    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.engine.stop()).map_err(runtime)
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
