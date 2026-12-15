include!("../src/main.rs");

use crate::player::{PikafishPlayer, PikafishPlayerConfig, Player};
use crate::rule::ChessGame;

#[tokio::test]
#[ignore = "requires the local Pikafish executable and pikafish.nnue"]
async fn concurrent_players_and_new_game() -> anyhow::Result<()> {
    let (mut first, worker) = PikafishPlayer::start(PikafishPlayerConfig {
        nodes: 500,
        ..test_config()
    })
    .await?;
    let mut second = first.clone();
    let mut game = ChessGame::start_pos();
    let mut endgame =
        ChessGame::from_fen("2baka3/3P3N1/bN7/7nc/9/4C1P2/P5n1P/B3R3B/4Apr2/2RAK3c w - - 0 1")
            .unwrap();
    let board = game.board().clone();
    let (red, other) = tokio::join!(first.best_move(&mut game), second.best_move(&mut endgame));
    assert_eq!(game.board(), &board);
    endgame.apply_move(other).unwrap();
    game.apply_move(red).unwrap();
    first.apply_move(red);

    let black = first.try_best_move(&mut game).await?;
    game.apply_move(black).unwrap();
    game.undo_move();
    assert!(game
        .legal_moves()
        .contains(&first.try_best_move(&mut game).await?));

    second.new_game().await?;
    let reply = second.try_best_move(&mut game).await?;
    game.apply_move(reply).unwrap();
    drop((first, second));
    worker.await??;
    Ok(())
}

#[tokio::test]
#[ignore = "requires the local Pikafish executable and pikafish.nnue"]
async fn pikafish_endgames() -> anyhow::Result<()> {
    use crate::rule::Color;

    #[derive(Clone, serde::Deserialize)]
    struct Endgame {
        title: String,
        fen: String,
        winner: String,
        #[serde(rename = "mateIn")]
        mate_in: i32,
    }

    let data = std::fs::read("../data/endgame/endgames.wins.json")?;
    let cases: Vec<Endgame> = serde_json::from_slice(&data)?;
    let (player, worker) = PikafishPlayer::start(test_config()).await?;
    let mut games = tokio::task::JoinSet::new();

    // 六局并发，红黑双方的所有请求都交给同一个进程。
    for mate_in in [1, -1, 2, -2, 3, -3] {
        let case = cases
            .iter()
            .find(|case| case.mate_in == mate_in)
            .unwrap()
            .clone();
        let mut red = player.clone();
        let mut black = player.clone();
        games.spawn(async move {
            let mut game = ChessGame::from_fen(&case.fen).expect(&case.title);
            assert!(!game.status().is_terminal(), "{}", case.title);
            let status = arena::play_game(&mut game, &mut red, &mut black, usize::MAX).await?;
            let winner = status.winner().map(|side| match side {
                Color::Red => "red",
                Color::Black => "black",
            });
            println!(
                "{}: {:?}, {:?}, {} 着",
                case.title,
                winner,
                status.reason(),
                game.moves().count()
            );
            assert_eq!(winner, Some(case.winner.as_str()), "{}", case.title);
            Ok::<_, anyhow::Error>(())
        });
    }
    drop(player);
    while let Some(result) = games.join_next().await {
        result??;
    }
    worker.await??;
    Ok(())
}

fn test_config() -> PikafishPlayerConfig {
    PikafishPlayerConfig {
        executable: std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../pikafish/Pikafish-Linux-x86-64-universal"),
        threads: 1,
        hash_mb: 16,
        nodes: 10_000,
        queue_capacity: 128,
    }
}
