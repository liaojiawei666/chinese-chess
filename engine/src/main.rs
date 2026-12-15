mod arena;
#[cfg(unix)]
mod bridge;
mod config;
mod constants;
#[cfg(unix)]
mod evaluation;
mod player;
mod rule;
mod selfplay;

use std::io::{Error, ErrorKind};
use tokio::sync::mpsc;
use tokio::task::JoinSet;

use crate::selfplay::selfplay_worker;

#[cfg(unix)]
use crate::bridge::{
    inference::{CNNEvaluator, InferenceBatch},
    train_sample,
    unix_socket::UnixSocketServer,
};

#[cfg(unix)]
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    use config::{Config, Mode};
    use tokio::net::UnixListener;

    match std::env::args().nth(1).as_deref() {
        Some("--policy-positions") => return bridge::write_policy_positions(false),
        Some("--supervised-positions") => return bridge::write_policy_positions(true),
        _ => {}
    }

    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let Config {
        num_parallel_games,
        player,
        inference,
        mode,
    } = Config::read()?;
    let listener = UnixListener::bind(inference.socket)?;
    let training = match &mode {
        Mode::Selfplay {
            train_sample_socket,
            ..
        } => Some(UnixListener::bind(train_sample_socket)?),
        Mode::Evaluate { .. } | Mode::Arena { .. } => None,
    };
    // 两个监听地址都已就绪后，Python 才开始连接。
    println!("ready");
    // Arena 依次连接当前模型和上次评估模型，两路沿用相同的批推理协议。
    let make_batcher = |infer_backend| {
        let (tx, eval_rx) = mpsc::channel(inference.batch_size);
        let batcher = InferenceBatch {
            eval_rx,
            batch_size: inference.batch_size,
            timeout: std::time::Duration::from_millis(inference.timeout_ms),
            infer_backend,
            replies: Default::default(),
        };
        (tx, batcher)
    };
    let (eval_tx, mut batcher) = make_batcher(UnixSocketServer::accept(&listener).await?);
    match mode {
        Mode::Arena { endgames } => {
            let (old_tx, mut old_batcher) =
                make_batcher(UnixSocketServer::accept(&listener).await?);
            let games = evaluation::evaluate(
                num_parallel_games,
                player,
                CNNEvaluator(eval_tx),
                evaluation::Opponent::Previous(CNNEvaluator(old_tx)),
                endgames,
            );
            let (score, _, _) = tokio::try_join!(
                games,
                async { Ok::<_, anyhow::Error>(batcher.eval_batch(1).await?) },
                async { Ok::<_, anyhow::Error>(old_batcher.eval_batch(1).await?) }
            )?;
            drop((batcher, old_batcher));
            println!("{}", serde_json::to_string(&score)?);
            return Ok(());
        }
        Mode::Evaluate { pikafish, endgames } => {
            let (opponent, worker) = player::PikafishPlayer::start(pikafish).await?;
            let games = evaluation::evaluate(
                num_parallel_games,
                player,
                CNNEvaluator(eval_tx),
                evaluation::Opponent::Pikafish(opponent),
                endgames,
            );
            let (score, _) = tokio::try_join!(games, async {
                Ok::<_, anyhow::Error>(batcher.eval_batch(1).await?)
            })?;
            worker.await??;
            // Python 读到推理连接 EOF 后才读取 stdout，先释放连接避免大结果堵塞管道。
            drop(batcher);
            println!("{}", serde_json::to_string(&score)?);
            return Ok(());
        }
        Mode::Selfplay {
            game_queue_capacity,
            train_sample_batch_size,
            ..
        } => {
            let training = UnixSocketServer::accept(&training.unwrap()).await?;
            let (game_tx, game_rx) = mpsc::channel(game_queue_capacity);
            let mut workers = JoinSet::new();
            for worker_id in 0..num_parallel_games {
                workers.spawn(selfplay_worker(
                    worker_id,
                    CNNEvaluator(eval_tx.clone()),
                    game_tx.clone(),
                    player,
                ));
            }
            drop(eval_tx);
            drop(game_tx);

            let samples = train_sample::send_samples(training, game_rx, train_sample_batch_size);
            let inference = batcher.eval_batch(2);
            // 先停止对局，再释放通道，避免仍在等待推理的 worker 收到断开错误。
            tokio::pin!(samples, inference);
            let result = tokio::select! {
                result = &mut samples => result,
                result = &mut inference => result,
                worker = workers.join_next() => match worker {
                    Some(Err(error)) => Err(Error::other(error)),
                    _ => Err(Error::other("self-play worker stopped unexpectedly")),
                },
            };
            workers.shutdown().await;
            match result {
                Err(err)
                    if matches!(
                        err.kind(),
                        ErrorKind::BrokenPipe
                            | ErrorKind::ConnectionReset
                            | ErrorKind::UnexpectedEof
                    ) =>
                {
                    tracing::info!("Python disconnected, stopping self-play");
                    Ok(())
                }
                other => other.map_err(Into::into),
            }
        }
    }
}

#[cfg(not(unix))]
fn main() {
    eprintln!("engine requires Unix socket support");
    std::process::exit(1);
}
