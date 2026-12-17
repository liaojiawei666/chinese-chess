use engine::{SelfplayEngine, config::SelfplayConfig};
use serde_json::json;

fn selfplay_config() -> SelfplayConfig {
    serde_json::from_value(json!({
        "num_parallel_games": 2,
        "game_queue_capacity": 2,
        "train_sample_batch_size": 2,
        "inference": {"batch_size": 1, "timeout_ms": 2},
        "player": {
            "num_simulations": 1,
            "fast_simulations": 1,
            "full_search_prob": 1.0,
            "c_puct": 1.5,
            "temperature": 0.0,
            "dirichlet_alpha": 0.15,
            "dirichlet_fraction": 0.0
        }
    }))
    .unwrap()
}

#[test]
fn stop_unblocks_consumers_with_two_outstanding_batches() {
    let engine = SelfplayEngine::start(selfplay_config()).unwrap();
    let _first = engine.next_batch().unwrap();
    let _second = engine.next_batch().unwrap();
    std::thread::scope(|scope| {
        let inference = scope.spawn(|| engine.next_batch());
        engine.stop().unwrap();
        assert!(inference.join().unwrap().is_none());
    });
    engine.stop().unwrap();
}
