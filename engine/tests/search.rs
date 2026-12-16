use engine::inference::UniformEvaluator;
use engine::player::{MctsPlayer, MctsPlayerConfig, Player};
use engine::rule::{ChessGame, Color};
use engine::selfplay::play_one_game;

fn config(num_simulations: usize) -> MctsPlayerConfig {
    MctsPlayerConfig {
        num_simulations,
        c_puct: 1.5,
        dirichlet_alpha: 0.15,
        dirichlet_fraction: 0.0,
        min_dirichlet_fraction: 0.0,
        min_temperature: 0.0,
        temperature_decay_moves: 80,
        dirichlet_decay_moves: 120,
        temperature: 0.0,
    }
}

#[tokio::test]
async fn best_move_keeps_game_unchanged() {
    let mut game = ChessGame::start_pos();
    let mut player = MctsPlayer::new(UniformEvaluator, config(32));
    let board = game.board().get_piece_index_board();
    let mut legal_moves = game.legal_moves();

    let best = player.best_move(&mut game).await.unwrap();

    assert_eq!(board, game.board().get_piece_index_board());
    assert_eq!(game.board().side_to_move(), Color::Red);
    assert_eq!(game.recent_moves(6).len(), 0);
    let mut restored = game.legal_moves();
    legal_moves.sort_unstable_by_key(|mv| mv.action());
    restored.sort_unstable_by_key(|mv| mv.action());
    assert_eq!(restored, legal_moves);
    let visits = player.policy_weights();
    assert_eq!(visits.iter().map(|(_, n)| n).sum::<u32>(), 32);
    assert_eq!(best, visits.iter().max_by_key(|(_, n)| n).unwrap().0);
}

#[tokio::test]
async fn test_mcts_policy_target_legal_only() {
    let mut player = MctsPlayer::new(UniformEvaluator, config(2));
    let samples = play_one_game(&mut player).await.unwrap();
    assert!(!samples.is_empty());
    for sample in samples {
        let sum: f32 = sample.policy.iter().map(|(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-5);
        for (action, prob) in sample.policy {
            assert!(sample.input.legal_moves.contains(&action));
            assert!((0.0..=1.0).contains(&prob));
        }
    }
}

#[tokio::test]
async fn apply_move_reuses_search_tree() {
    let mut game = ChessGame::start_pos();
    let mut player = MctsPlayer::new(UniformEvaluator, config(64));
    let best = player.best_move(&mut game).await.unwrap();
    let best_visits = player
        .policy_weights()
        .iter()
        .map(|(_, n)| *n)
        .max()
        .unwrap();
    assert!(best_visits > 1);

    game.apply_move(best).unwrap();
    player.apply_move(best);
    assert!(player.policy_weights().is_empty());
    assert_eq!(game.board().side_to_move(), Color::Black);

    player.best_move(&mut game).await.unwrap();
    let total_visits: u32 = player.policy_weights().iter().map(|(_, n)| n).sum();
    // 第一次访问只展开节点，后续访问才计入该节点的出边。
    assert_eq!(total_visits, 64 + best_visits - 1);
}

#[tokio::test]
async fn test_full_game_terminates() {
    let mut game = ChessGame::start_pos();
    let mut player = MctsPlayer::new(UniformEvaluator, config(8));

    for _ in 0..engine::constants::MAX_TOTAL_PLIES {
        if game.status().is_terminal() {
            break;
        }
        let mv = player.best_move(&mut game).await.unwrap();
        game.apply_move(mv).unwrap();
        player.apply_move(mv);
    }
    assert!(game.status().is_terminal());
}

#[tokio::test]
async fn new_game_resets_search_statistics() {
    let mut player = MctsPlayer::new(UniformEvaluator, config(8));
    player.best_move(&mut ChessGame::start_pos()).await.unwrap();
    assert!(!player.policy_weights().is_empty());

    player.new_game();
    assert!(player.policy_weights().is_empty());
    player.best_move(&mut ChessGame::start_pos()).await.unwrap();
    let total_visits: u32 = player.policy_weights().iter().map(|(_, count)| count).sum();
    assert_eq!(total_visits, 8);
}

#[tokio::test]
async fn evaluation_move_limit_preserves_game_status() {
    use engine::rule::{Move, Position};

    struct FixedMove(Move);
    impl Player for FixedMove {
        async fn best_move(&mut self, _: &mut ChessGame) -> anyhow::Result<Move> {
            Ok(self.0)
        }
    }

    let mut red = FixedMove(Move::new(Position::new(7, 7), Position::new(4, 7)));
    let mut black = FixedMove(Move::new(Position::new(7, 2), Position::new(4, 2)));
    let mut game = ChessGame::start_pos();
    let status = engine::play_game(&mut game, &mut red, &mut black, 2)
        .await
        .unwrap();
    assert_eq!(game.moves().count(), 2);
    assert!(!status.is_terminal());
    assert_eq!(game.status(), status);

    // 最后一步恰好将杀，保留真实胜负。
    let mut game = ChessGame::from_fen("3k5/3a5/3R5/9/9/9/9/9/4R4/4K4 w").unwrap();
    let mut red = FixedMove(Move::new(Position::new(4, 8), Position::new(4, 0)));
    let status = engine::play_game(&mut game, &mut red, &mut black, 1)
        .await
        .unwrap();
    assert_eq!(status.winner(), Some(Color::Red));
}

#[tokio::test]
async fn proven_move_is_the_only_policy_target_even_with_temperature() {
    let mut game = ChessGame::from_fen("4k4/3R5/5R3/9/9/4P4/9/9/9/4K4 w").unwrap();
    let mut settings = config(128);
    settings.temperature = 1.0;
    let mut player = MctsPlayer::new(UniformEvaluator, settings);
    let mv = player.best_move(&mut game).await.unwrap();
    assert_eq!(player.policy_weights(), &[(mv, 1)]);
    assert!(game.apply_move(mv).unwrap().is_terminal());
}
