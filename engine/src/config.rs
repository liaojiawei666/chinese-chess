use crate::player::{MctsPlayerConfig, PikafishPlayerConfig};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Config {
    pub num_parallel_games: usize,
    pub player: MctsPlayerConfig,
    pub inference: InferenceConfig,
    #[serde(flatten)]
    pub mode: Mode,
}

#[derive(Deserialize)]
pub struct InferenceConfig {
    pub batch_size: usize,
    pub timeout_ms: u64,
}

#[derive(Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Mode {
    Selfplay {
        game_queue_capacity: usize,
        train_sample_batch_size: usize,
    },
    Arena {
        endgames: Vec<Endgame>,
    },
    Evaluate {
        pikafish: PikafishPlayerConfig,
        endgames: Vec<Endgame>,
    },
}

#[derive(Deserialize)]
pub struct Endgame {
    pub fen: String,
    pub winner: WinningSide,
    pub max_moves: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WinningSide {
    Red,
    Black,
}
