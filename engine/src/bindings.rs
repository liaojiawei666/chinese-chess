mod play;
mod data;
pub mod inference;
mod selfplay;
use data::unpack_samples;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
pub fn runtime(error: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

pub fn json_input<T: serde::de::DeserializeOwned>(obj: &Bound<'_, PyAny>) -> PyResult<T> {
    let text: String = obj
        .py()
        .import("json")?
        .call_method1("dumps", (obj,))?
        .extract()?;
    serde_json::from_str(&text).map_err(|e| PyValueError::new_err(e.to_string()))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<play::PyChessGame>()?;
    module.add_class::<play::PyMctsPlayer>()?;
    module.add_class::<selfplay::PySelfplay>()?;
    module.add_function(wrap_pyfunction!(unpack_samples, module)?)?;
    Ok(())
}
