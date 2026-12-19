use super::{json_input, runtime};
use crate::inference::Ready;
use crate::{SelfplayEngine, config::SelfplayConfig};
use pyo3::{
    buffer::PyBuffer,
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict},
};

#[pyclass(name = "Selfplay")]
pub(crate) struct PySelfplay {
    // 字段按声明顺序析构。先停止引擎，再释放 Tensor 和导出的内存。
    engine: SelfplayEngine,
    _input_memory: PyBuffer<u8>,
    _output_memory: PyBuffer<u8>,
    inputs: Py<PyAny>,
    outputs: Py<PyAny>,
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
        let inputs = memory(
            input_buffer,
            config.inference.batch_size,
            config.inference.input_slots,
        )?;
        let outputs = memory(
            output_buffer,
            config.inference.batch_size,
            config.inference.output_slots,
        )?;
        let bytes = |export: &PyBuffer<u8>| {
            std::ptr::slice_from_raw_parts_mut(export.buf_ptr().cast::<u8>(), export.len_bytes())
        };
        // SAFETY: 导出对象保活连续内存，Python 仅在槽位交接期间访问对应视图。
        let engine = unsafe { SelfplayEngine::start(config, bytes(&inputs), bytes(&outputs)) }
            .map_err(runtime)?;
        Ok(Self {
            engine,
            _input_memory: inputs,
            _output_memory: outputs,
            inputs: input_buffer.clone().unbind(),
            outputs: output_buffer.clone().unbind(),
        })
    }

    fn next_infer_input_batch(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let Some(batch) = py.detach(|| self.engine.inference().next_input()) else {
            return Ok(None);
        };
        self.view(py, &self.inputs, batch).map(Some)
    }

    fn release_input(&self, batch_id: u64) -> PyResult<()> {
        self.engine
            .inference()
            .release_input(batch_id)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn acquire_output(&self, py: Python<'_>, batch_id: u64) -> PyResult<Option<Py<PyAny>>> {
        let Some(batch) = py
            .detach(|| self.engine.inference().acquire_output(batch_id))
            .map_err(runtime)?
        else {
            return Ok(None);
        };
        self.view(py, &self.outputs, batch).map(Some)
    }

    fn submit_output(&self, py: Python<'_>, batch_id: u64) -> PyResult<()> {
        py.detach(|| self.engine.inference().submit_output(batch_id))
            .map_err(runtime)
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

impl PySelfplay {
    fn view(&self, py: Python<'_>, buffer: &Py<PyAny>, batch: Ready) -> PyResult<Py<PyAny>> {
        buffer
            .call_method1(
                py,
                "_batch",
                (
                    batch.slot_id,
                    batch.batch_id,
                    batch.position_count,
                    batch.action_count,
                ),
            )
            .inspect_err(|_| {
                let _ = py.detach(|| self.engine.stop());
            })
    }
}

fn memory(buffer: &Bound<'_, PyAny>, size: usize, slots: usize) -> PyResult<PyBuffer<u8>> {
    if buffer.len()? != slots || buffer.getattr("batch_size")?.extract::<usize>()? != size {
        return Err(PyValueError::new_err(
            "inference buffer dimensions do not match config",
        ));
    }
    let export = PyBuffer::<u8>::get(&buffer.getattr("storage")?.call_method0("numpy")?)?;
    if export.readonly() || !export.is_c_contiguous() {
        return Err(PyValueError::new_err("expected contiguous writable bytes"));
    }
    Ok(export)
}
