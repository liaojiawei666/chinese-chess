use engine::{
    data::{CHANNELS, SQUARES},
    selfplay::{SelfplayConfig, SelfplayEngine},
};
use serde_json::json;

fn selfplay_config() -> SelfplayConfig {
    serde_json::from_value(json!({
        "num_parallel_games": 2,
        "game_queue_capacity": 2,
        "inference": {"max_batch_size": 1, "timeout_ms": 2, "input_slots": 4, "output_slots": 4},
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

fn with_engine(config: SelfplayConfig, test: impl FnOnce(&SelfplayEngine)) {
    let cfg = &config.inference;
    let max_moves = 16 * (SQUARES - 1);
    let mut inputs =
        vec![0u16; cfg.input_slots * cfg.max_batch_size * (CHANNELS * SQUARES / 2 + max_moves + 1)];
    let mut outputs = vec![0f32; cfg.output_slots * cfg.max_batch_size * (max_moves + 1)];
    // SAFETY: 测试独占两块内存，先析构引擎再释放数组。
    let engine = unsafe {
        SelfplayEngine::start(
            config,
            bytemuck::cast_slice_mut(&mut inputs),
            bytemuck::cast_slice_mut(&mut outputs),
        )
    }
    .unwrap();
    test(&engine);
}

#[test]
fn stop_unblocks_consumers_with_two_outstanding_batches() {
    with_engine(selfplay_config(), |engine| {
        let _first = engine.inference().next_input().unwrap();
        let _second = engine.inference().next_input().unwrap();
        std::thread::scope(|scope| {
            let inference = scope.spawn(|| engine.inference().next_input());
            engine.stop().unwrap();
            assert!(inference.join().unwrap().is_none());
        });
        engine.stop().unwrap();
    });
}

#[test]
fn stop_unblocks_output_and_input_waiters() {
    let mut config = selfplay_config();
    config.num_parallel_games = 3;
    config.inference.input_slots = 1;
    config.inference.output_slots = 1;
    with_engine(config, |engine| {
        let first = engine.inference().next_input().unwrap();
        engine.inference().release_input(first.batch_id).unwrap();
        let second = engine.inference().next_input().unwrap();
        engine.inference().release_input(second.batch_id).unwrap();
        let _third = engine.inference().next_input().unwrap();
        let _held = engine
            .inference()
            .acquire_output(first.batch_id)
            .unwrap()
            .unwrap();
        std::thread::scope(|scope| {
            let output = scope.spawn(|| engine.inference().acquire_output(second.batch_id));
            let next = scope.spawn(|| engine.inference().next_input());
            engine.stop().unwrap();
            assert!(output.join().unwrap().unwrap().is_none());
            assert!(next.join().unwrap().is_none());
        });
    });
}

#[test]
fn selfplay_returns_individually_decodable_samples() {
    let mut config = selfplay_config();
    config.num_parallel_games = 1;
    with_engine(config, |engine| {
        assert!(engine.try_samples(0).is_err());
        assert!(engine.try_samples(1).unwrap().is_none());
        let inference = engine.inference();
        // 测试缓冲区已填零，直接提交中性估值和全零策略。
        for _ in 0..1000 {
            let batch = inference.next_input().unwrap();
            inference.release_input(batch.batch_id).unwrap();
            inference.acquire_output(batch.batch_id).unwrap().unwrap();
            inference.submit_output(batch.batch_id).unwrap();
            if let Some(rows) = engine.try_samples(1).unwrap() {
                assert_eq!(rows.len(), 1);
                let decoded = engine::data::TrainingBatch::unpack(&rows, &[false]).unwrap();
                assert_eq!(decoded.states.len(), 1);
                assert!(decoded.legal[0].iter().any(|&legal| legal));
                return;
            }
        }
        panic!("no samples after 1000 inference requests");
    });
}
