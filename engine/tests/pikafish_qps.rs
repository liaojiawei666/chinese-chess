include!("../src/main.rs");

use player::{PikafishPlayer, PikafishPlayerConfig, Player};
use rand::{seq::SliceRandom, SeedableRng};
use rule::{ChessGame, Move, Position};

#[derive(serde::Deserialize)]
struct Case {
    fen: String,
    moves: Vec<String>,
    #[serde(rename = "mateIn")]
    mate: i32,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "local Pikafish throughput benchmark"]
async fn pikafish_qps() -> anyhow::Result<()> {
    let data = std::fs::read("../data/endgame/endgames.wins.json")?;
    let cases: Vec<Case> = serde_json::from_slice(&data)?;
    let mut rng = rand::rngs::SmallRng::seed_from_u64(0);
    let mut sample = Vec::new();
    for range in [2..=5, 6..=10, 11..=i32::MAX] {
        let group: Vec<_> = cases.iter().filter(|c| range.contains(&c.mate)).collect();
        sample.extend(group.choose_multiple(&mut rng, 72).copied());
    }
    sample.shuffle(&mut rng);
    let mut threads: Vec<u32> = (1..=28).collect();
    for round in 1..=3 {
        threads.shuffle(&mut rng);
        for &n in &threads {
            let config = PikafishPlayerConfig {
                executable: "../pikafish/Pikafish-Linux-x86-64-universal".into(),
                threads: n,
                hash_mb: 16,
                nodes: 10_000,
                queue_capacity: 128,
            };
            let mut positions = Vec::new();
            for case in &sample {
                let mut game = ChessGame::from_fen(&case.fen).unwrap();
                let m = case.moves[0].as_bytes();
                let square = |i: usize| Position::new((m[i] - b'a') as i8, (b'9' - m[i + 1]) as i8);
                game.apply_move(Move::new(square(0), square(2))).unwrap();
                assert!(!game.status().is_terminal());
                positions.push(game);
            }
            let (mut player, worker) = PikafishPlayer::start(config).await?;
            for game in &mut positions[..24] {
                player.try_best_move(game).await?;
            }
            let mut games = tokio::task::JoinSet::new();
            let mut pending = positions.into_iter().skip(24);
            let start = std::time::Instant::now();
            loop {
                while games.len() < 128 {
                    let Some(mut game) = pending.next() else {
                        break;
                    };
                    let mut opponent = player.clone();
                    games.spawn(async move { opponent.try_best_move(&mut game).await });
                }
                let Some(result) = games.join_next().await else {
                    break;
                };
                result??;
            }
            let secs = start.elapsed().as_secs_f64();
            println!("QPS {round} {n} {secs:.6} {:.2}", 192.0 / secs);
            drop(player);
            worker.await??;
        }
    }
    Ok(())
}
