//! 批量复盘后从空树搜索，输出训练使用的根访问次数。由 search_validation.py 驱动。
use anyhow::{ensure, Context, Result};
use engine::{
    config::InferenceConfig,
    inference::{batcher, ExpandedInferenceBatch},
    player::{MctsPlayer, MctsPlayerConfig, Player},
    rule::{ChessGame, Move},
};
use std::io::{self, Read, Write};
use tokio::{sync::mpsc, task::JoinSet};

fn infer(batch: ExpandedInferenceBatch) -> Result<()> {
    let mut out = io::stdout().lock();
    let n = batch.response.size();
    let m = batch.actions.len();
    out.write_all(&(n as u32).to_le_bytes())?;
    out.write_all(&(m as u32).to_le_bytes())?;
    let mut data = Vec::new();
    for offset in &batch.response.offsets {
        data.extend(offset.to_le_bytes());
    }
    data.extend(batch.states.into_iter().map(|x| x as u8));
    for action in batch.actions {
        data.extend(action.to_le_bytes());
    }
    out.write_all(&data)?;
    out.flush()?;
    data.resize(4 * (n + m), 0);
    io::stdin().read_exact(&mut data)?;
    let values: Vec<_> = data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    batch.response.complete(&values[..n], &values[n..])
}

#[tokio::main(worker_threads = 6)]
async fn main() -> Result<()> {
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    let (player, histories): (MctsPlayerConfig, Vec<Vec<u16>>) = serde_json::from_str(&line)?;
    if std::env::args().nth(1).as_deref() == Some("--check") {
        let mut boards = Vec::new();
        for history in histories {
            let mut game = ChessGame::start_pos();
            for action in history {
                if game.status().is_terminal() {
                    break;
                }
                game.apply_move(Move::from_action(action).context("bad action")?)
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            }
            boards.push(
                (!game.status().is_terminal())
                    .then(|| game.board().get_piece_index_board().as_flattened().to_vec()),
            );
        }
        serde_json::to_writer(io::stdout(), &boards)?;
        return Ok(());
    }
    let config = InferenceConfig {
        batch_size: 512,
        timeout_ms: 2,
    };
    let (tx, mut rx) = mpsc::channel::<ExpandedInferenceBatch>(2);
    let (evaluator, run) = batcher(&config, 0, 2, tx);
    let producer = tokio::spawn(run);
    let mut games = JoinSet::new();
    let mut results = vec![vec![]; histories.len()];
    for (id, history) in histories.into_iter().enumerate() {
        let mut search = MctsPlayer::new(evaluator.clone(), player);
        games.spawn(async move {
            let mut game = ChessGame::start_pos();
            for action in history {
                let mv = Move::from_action(action).context("bad action")?;
                game.apply_move(mv)
                    .map_err(|e| anyhow::anyhow!("case {id}: {e:?}"))?;
            }
            ensure!(!game.status().is_terminal(), "terminal position {id}");
            search.best_move(&mut game).await?;
            let weights = search
                .policy_weights()
                .iter()
                .map(|(mv, n)| (mv.action(), *n))
                .collect::<Vec<_>>();
            Ok::<_, anyhow::Error>((id, weights))
        });
    }
    drop(evaluator);
    while let Some(batch) = rx.recv().await {
        infer(batch)?;
    }
    producer.await??;
    while let Some(done) = games.join_next().await {
        let (id, weights) = done??;
        results[id] = weights;
    }
    io::stdout().write_all(&0u32.to_le_bytes())?;
    serde_json::to_writer(io::stdout(), &results)?;
    Ok(())
}
