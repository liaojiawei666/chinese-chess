mod engine;
mod policy;
pub mod stats;
mod worker;

use crate::{inference::InferenceConfig, player::MctsPlayerConfig};
pub use engine::SelfplayEngine;
pub use policy::PolicyConfig;
pub use worker::play_one_game;

#[derive(serde::Deserialize)]
pub struct SelfplayConfig {
    pub num_parallel_games: usize,
    pub game_queue_capacity: usize,
    #[serde(default)]
    pub policy: PolicyConfig,
    pub player: MctsPlayerConfig,
    pub inference: InferenceConfig,
}
