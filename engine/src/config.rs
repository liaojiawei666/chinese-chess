use crate::player::MctsPlayerConfig;
use serde::Deserialize;

#[derive(Deserialize)]
pub struct InferenceConfig {
    pub batch_size: usize,
    pub timeout_ms: u64,
    pub input_slots: usize,
    pub output_slots: usize,
}

#[derive(Deserialize)]
pub struct SelfplayConfig {
    pub num_parallel_games: usize,
    pub game_queue_capacity: usize,
    pub train_sample_batch_size: usize,
    pub player: MctsPlayerConfig,
    pub inference: InferenceConfig,
}
