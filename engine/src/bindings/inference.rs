use super::runtime;
use crate::inference::{BatchId, InferBatchMeta, Inference, InferenceConfig};
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*};

/// 持有 Python 缓冲区和导出的内存，必须在对应引擎停止后才能释放。
pub struct Buffers {
    input_memory: PyBuffer<u8>,
    output_memory: PyBuffer<u8>,
    inputs: Py<PyAny>,
    outputs: Py<PyAny>,
}
impl Buffers {
    pub fn new(
        input_buffer: &Bound<'_, PyAny>,
        output_buffer: &Bound<'_, PyAny>,
        config: &InferenceConfig,
    ) -> PyResult<Self> {
        let inputs = memory(input_buffer, config.max_batch_size, config.input_slots)?;
        let outputs = memory(output_buffer, config.max_batch_size, config.output_slots)?;
        Ok(Self {
            input_memory: inputs,
            output_memory: outputs,
            inputs: input_buffer.clone().unbind(),
            outputs: output_buffer.clone().unbind(),
        })
    }

    pub fn memory(&self) -> (*mut [u8], *mut [u8]) {
        let bytes = |export: &PyBuffer<u8>| {
            std::ptr::slice_from_raw_parts_mut(export.buf_ptr().cast::<u8>(), export.len_bytes())
        };
        (bytes(&self.input_memory), bytes(&self.output_memory))
    }
    pub fn next_infer_input_batch(
        &self,
        service: &Inference,
        py: Python<'_>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let Some(meta) = py.detach(|| service.next_input()) else {
            return Ok(None);
        };
        self.batch_view(py, &self.inputs, meta).map(Some)
    }

    pub fn release_input(&self, service: &Inference, batch_id: u64) -> PyResult<()> {
        service
            .release_input(BatchId(batch_id))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn acquire_output(
        &self,
        service: &Inference,
        py: Python<'_>,
        batch_id: u64,
        on_view_error: impl FnOnce(),
    ) -> PyResult<Option<Py<PyAny>>> {
        let Some(meta) = py
            .detach(|| service.acquire_output(BatchId(batch_id)))
            .map_err(runtime)?
        else {
            return Ok(None);
        };
        self.batch_view(py, &self.outputs, meta)
            .inspect_err(|_| on_view_error())
            .map(Some)
    }

    pub fn submit_output(
        &self,
        service: &Inference,
        py: Python<'_>,
        batch_id: u64,
    ) -> PyResult<()> {
        py.detach(|| service.submit_output(BatchId(batch_id)))
            .map_err(runtime)
    }

    fn batch_view(
        &self,
        py: Python<'_>,
        buffer: &Py<PyAny>,
        meta: InferBatchMeta,
    ) -> PyResult<Py<PyAny>> {
        buffer.call_method1(
            py,
            "_batch",
            (
                meta.slot_id.0,
                meta.batch_id.0,
                meta.position_count,
                meta.action_count,
            ),
        )
    }
}

fn memory(
    buffer: &Bound<'_, PyAny>,
    max_batch_size: usize,
    slots: usize,
) -> PyResult<PyBuffer<u8>> {
    if buffer.len()? != slots
        || buffer.getattr("max_batch_size")?.extract::<usize>()? != max_batch_size
    {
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
