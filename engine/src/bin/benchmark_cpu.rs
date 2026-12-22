//! cargo run --release --bin benchmark_cpu
//! 每列代表一种模拟 GPU 速度。按实际局面数线性缩放满批耗时。
use anyhow::{Context, Result};
use engine::{
    data::{SQUARES, State},
    inference::InferenceConfig,
    player::MctsPlayerConfig,
    selfplay::{SelfplayConfig, SelfplayEngine},
};
use std::{
    thread,
    time::{Duration, Instant},
};

const CASES: [(usize, usize); 3] = [(512, 4), (1024, 4), (2048, 3)];
const TIMEOUTS_MS: [u64; 2] = [2, 3];
// 以 3070 每 512 局面约 10 ms 为基准，其他档位为模拟倍率。
const PROFILES: [(&str, u32); 3] = [("CPU", 0), ("3070", 10_000), ("4090", 2_500)];

fn latency(positions: usize, us_per_512: u32) -> Duration {
    Duration::from_micros(u64::from(us_per_512)) * positions as u32 / 512
}

fn measure(
    batch: usize,
    slots: usize,
    timeout_ms: u64,
    us_per_512: u32,
    warmup: Duration,
    duration: Duration,
) -> Result<(f64, f64)> {
    let config = SelfplayConfig {
        num_parallel_games: batch * slots,
        game_queue_capacity: 32,
        policy: Default::default(),
        player: MctsPlayerConfig {
            num_simulations: 8,
            fast_simulations: 8,
            full_search_prob: 1.0,
            c_puct: 1.5,
            dirichlet_alpha: 0.15,
            dirichlet_fraction: 0.25,
            min_dirichlet_fraction: 0.0,
            temperature: 1.0,
            min_temperature: 0.0,
            temperature_decay_moves: 30,
            dirichlet_decay_moves: 50,
        },
        inference: InferenceConfig {
            max_batch_size: batch,
            timeout_ms,
            input_slots: slots,
            output_slots: slots,
        },
    };
    // 与 inference/slot.rs 一致，输入槽尾部为每局的动作数，输出槽先放估值再放策略。
    let max_moves = 16 * (SQUARES - 1);
    let input_stride = batch * (size_of::<State>() / 2 + max_moves + 1);
    let output_stride = batch * (max_moves + 1);
    let mut inputs = vec![0u16; slots * input_stride];
    let mut outputs = vec![0f32; slots * output_stride];
    let input: *mut [u8] = bytemuck::cast_slice_mut(&mut inputs);
    let output: *mut [u8] = bytemuck::cast_slice_mut(&mut outputs);
    // SAFETY: 两个数组在引擎析构后才释放，运行期间只访问当前持有的槽位。
    let engine = unsafe { SelfplayEngine::start(config, input, output)? };
    let inference = engine.inference();
    let run = |window: Duration| -> Result<(f64, f64)> {
        let start = Instant::now();
        let (mut positions, mut batches) = (0usize, 0usize);
        loop {
            let meta = inference.next_input().context("inference stopped")?;
            let id = meta.batch_id;
            let out = inference.acquire_output(id)?.context("output closed")?;
            // SAFETY: 输入、输出槽都由本批独占，切片不跨越槽位归还。
            let (counts, probs) = unsafe {
                let counts = input
                    .cast::<u16>()
                    .add((meta.slot_id.0 + 1) * input_stride - batch);
                let probs = output
                    .cast::<f32>()
                    .add(out.slot_id.0 * output_stride + batch);
                (
                    std::slice::from_raw_parts(counts, meta.position_count),
                    std::slice::from_raw_parts_mut(probs, meta.action_count),
                )
            };
            let mut offset = 0;
            for &count in counts {
                let n = usize::from(count);
                if n > 0 {
                    probs[offset..offset + n].fill(1.0 / n as f32);
                    offset += n;
                }
            }
            assert_eq!(offset, meta.action_count);
            inference.release_input(id)?;
            let delay = latency(meta.position_count, us_per_512);
            if !delay.is_zero() {
                thread::sleep(delay);
            }
            inference.submit_output(id)?;
            positions += meta.position_count;
            batches += 1;
            while engine.try_samples(4096)?.is_some() {}
            let elapsed = start.elapsed();
            if elapsed >= window {
                return Ok((
                    positions as f64 / elapsed.as_secs_f64(),
                    positions as f64 / batches as f64,
                ));
            }
        }
    };
    run(warmup)?;
    let result = run(duration)?;
    engine.stop()?;
    Ok(result)
}

fn main() -> Result<()> {
    println!("万局面/秒（平均填充率） | 表头为模拟满批延迟，按实际批大小线性缩放");
    for (batch, slots) in CASES {
        println!("\nbatch={batch} slots={slots} games={}", batch * slots);
        print!("timeout");
        for (name, us_per_512) in PROFILES {
            print!(
                "{:>18}",
                format!(
                    "{name} {:.1} ms",
                    latency(batch, us_per_512).as_secs_f64() * 1000.0
                )
            );
        }
        println!();
        for timeout in TIMEOUTS_MS {
            print!("{timeout:>4} ms");
            for (_, us_per_512) in PROFILES {
                let (rate, avg) = measure(
                    batch,
                    slots,
                    timeout,
                    us_per_512,
                    Duration::from_secs(2),
                    Duration::from_secs(5),
                )?;
                print!(
                    "{:>18}",
                    format!(
                        "{:.2} ({:.1}%)",
                        rate / 10_000.0,
                        avg * 100.0 / batch as f64
                    )
                );
            }
            println!();
        }
    }
    Ok(())
}

#[test]
fn latency_scales_with_actual_size() {
    assert_eq!(latency(256, 10_000), Duration::from_millis(5));
    assert_eq!(latency(2048, 0), Duration::ZERO);
    assert_eq!(latency(512, 2_500), Duration::from_micros(2500));
}

#[test]
#[ignore = "runs all 18 selfplay configurations"]
fn smoke_matrix() -> Result<()> {
    for (batch, slots) in CASES {
        for timeout in TIMEOUTS_MS {
            for (_, us_per_512) in PROFILES {
                let (rate, avg) = measure(
                    batch,
                    slots,
                    timeout,
                    us_per_512,
                    Duration::from_millis(50),
                    Duration::from_millis(100),
                )?;
                assert!(rate > 0.0 && (1.0..=batch as f64).contains(&avg));
            }
        }
    }
    Ok(())
}
