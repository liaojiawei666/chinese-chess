#![feature(gen_blocks)]

pub mod config;
pub mod constants;
mod engine;
mod strength_evaluation;
pub mod inference;
pub mod player;
pub mod position;
pub mod train_data;
pub mod rule;
pub mod sample;
pub mod selfplay;

pub use engine::{run, Engine};
pub use strength_evaluation::{play_game, GameResult};

#[cfg(feature = "python")]
pub mod bindings;

#[cfg(feature = "python")]
#[pyo3::pymodule]
fn chess_engine(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    bindings::register(module)
}
