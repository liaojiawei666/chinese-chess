use engine::{config::Config, Engine};
use serde_json::json;

fn config(mode: &str) -> Config {
    serde_json::from_value(json!({
        "mode":mode, "num_parallel_games":2,
        "game_queue_capacity":2, "train_sample_batch_size":2,
        "inference":{"batch_size":1,"timeout_ms":2},
        "player":{"num_simulations":1,"c_puct":1.5,"temperature":0.0,
            "dirichlet_alpha":0.15,"dirichlet_fraction":0.0},
        "endgames":[{"fen":"rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w",
            "winner":"red","max_moves":2}]
    }))
    .unwrap()
}

#[test]
fn stop_unblocks_consumers_with_two_outstanding_batches() {
    let engine = Engine::start(config("selfplay")).unwrap();
    let _first = engine.next_batch().unwrap();
    let _second = engine.next_batch().unwrap();
    std::thread::scope(|scope| {
        let inference = scope.spawn(|| engine.next_batch());
        let samples = scope.spawn(|| engine.next_samples());
        engine.stop().unwrap();
        assert!(inference.join().unwrap().is_none());
        assert!(samples.join().unwrap().is_none());
    });
    engine.stop().unwrap();
}

#[test]
fn arena_routes_both_models_and_ends_the_stream() {
    let engine = Engine::start(config("arena")).unwrap();
    let mut models = [false; 2];
    while let Some(batch) = engine.next_batch() {
        models[batch.response.model_id as usize] = true;
        let count = batch.actions.len();
        batch
            .response
            .complete(&[0.], &vec![1. / count as f32; count])
            .unwrap();
    }
    assert_eq!(models, [true, true]);
    let results = serde_json::to_value(engine.result().unwrap()).unwrap();
    assert_eq!(results[0]["reason"], "move_limit");
    assert_eq!(results[0]["value"], 0);
}
