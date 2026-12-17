pub mod config;
pub mod constants;
mod engine;
pub mod inference;
pub mod player;
pub mod position;
pub mod replay_buffer;
pub mod rule;
pub mod sample;
pub mod selfplay;
pub mod stats;

pub use engine::SelfplayEngine;

#[cfg(feature = "python")]
pub mod bindings;

#[cfg(feature = "python")]
#[pyo3::pymodule]
fn chess_engine(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    bindings::register(module)
}
