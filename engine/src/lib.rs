pub mod constants;
pub mod data;
pub mod inference;
pub mod player;
pub mod rule;
pub mod selfplay;

#[cfg(feature = "python")]
pub mod bindings;

#[cfg(feature = "python")]
#[pyo3::pymodule]
fn chess_engine(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    bindings::register(module)
}
