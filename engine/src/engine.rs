use std::sync::atomic::{AtomicU64, Ordering};
use std::{sync::{Arc, Mutex}, thread};
use tokio::sync::{mpsc, oneshot};

use crate::{
    config::{Config, Mode},
    strength_evaluation::{GameResult, Opponent, evaluate_strength},
    inference::{ExpandedInferenceBatch, InferenceBatch, batcher},
    player::PikafishPlayer,
    selfplay::{pack_and_send_sample_batches, selfplay_worker},
};
use anyhow::{Result, ensure};
use tokio::{sync::mpsc::Sender, task::JoinSet};

/// 前端消费批次并完成应答。Arena 可独立路由两个模型，也可共用一个接收端。
pub async fn run<T: From<InferenceBatch>>(
    config: Config,
    current: Sender<T>,
    previous: Option<Sender<T>>,
    packed_sample_batch_tx: Option<Sender<Vec<u8>>>,
) -> Result<Vec<GameResult>> {
    run_counted(config, current, previous, packed_sample_batch_tx, Arc::default()).await
}

async fn run_counted<T: From<InferenceBatch>>(
    config: Config,
    current: Sender<T>,
    previous: Option<Sender<T>>,
    packed_sample_batch_tx: Option<Sender<Vec<u8>>>,
    moves: Arc<AtomicU64>,
) -> Result<Vec<GameResult>> {
    let Config {
        num_parallel_games,
        player,
        inference,
        mode,
    } = config;
    ensure!(
        num_parallel_games > 0 && inference.batch_size > 0,
        "parallel games and batch size must be positive"
    );
    let depth = if matches!(mode, Mode::Selfplay { .. }) {
        2
    } else {
        1
    };
    let (evaluator, batches) = batcher(&inference, 0, depth, current);
    match mode {
        Mode::Arena { endgames } => {
            let (old, old_batches) = batcher(
                &inference,
                1,
                1,
                previous.ok_or_else(|| anyhow::anyhow!("missing Arena channel"))?,
            );
            let games = evaluate_strength(
                num_parallel_games,
                player,
                evaluator,
                Opponent::Previous(old),
                endgames,
            );
            let (results, _, _) = tokio::try_join!(games, batches, old_batches)?;
            Ok(results)
        }
        Mode::Evaluate { pikafish, endgames } => {
            ensure!(pikafish.queue_capacity > 0, "empty Pikafish queue");
            let (opponent, worker) = PikafishPlayer::start(pikafish).await?;
            let games = evaluate_strength(
                num_parallel_games,
                player,
                evaluator,
                Opponent::Pikafish(opponent),
                endgames,
            );
            let (results, _) = tokio::try_join!(games, batches)?;
            worker.await??;
            Ok(results)
        }
        Mode::Selfplay {
            game_queue_capacity,
            train_sample_batch_size,
            ..
        } => {
            ensure!(
                game_queue_capacity > 0 && train_sample_batch_size > 0,
                "empty sample queue or batch"
            );
            let packed_sample_batch_tx =
                packed_sample_batch_tx.ok_or_else(|| anyhow::anyhow!("missing sample channel"))?;
            let (game_samples_tx, game_samples_rx) =
                tokio::sync::mpsc::channel(game_queue_capacity);
            let mut workers = JoinSet::new();
            for id in 0..num_parallel_games {
                workers.spawn(selfplay_worker(
                    id,
                    evaluator.clone(),
                    game_samples_tx.clone(),
                    player,
                    moves.clone(),
                ));
            }
            drop((game_samples_tx, evaluator));
            let result = tokio::select! {
                result = pack_and_send_sample_batches(packed_sample_batch_tx, game_samples_rx, train_sample_batch_size) => result.map_err(Into::into),
                result = batches => result,
                worker = workers.join_next() => match worker {
                    Some(Err(error)) => Err(error.into()),
                    Some(Ok(Err(error))) => Err(error),
                    _ => Err(anyhow::anyhow!("self-play worker stopped unexpectedly")),
                }
            };
            workers.shutdown().await;
            result?;
            Ok(vec![])
        }
    }
}

/// 同步调用方可由两个线程分别接收推理批次和训练样本。
pub struct Engine {
    moves: Arc<AtomicU64>,
    batches: Mutex<mpsc::Receiver<ExpandedInferenceBatch>>,
    packed_sample_batch_rx: Mutex<mpsc::Receiver<Vec<u8>>>,
    stop: Mutex<Option<oneshot::Sender<()>>>,
    worker: Mutex<Option<thread::JoinHandle<Result<Vec<GameResult>>>>>,
}

impl Engine {
    pub fn start(config: Config) -> Result<Self> {
        let (current, batches) = mpsc::channel(2);
        let previous = matches!(config.mode, Mode::Arena { .. }).then(|| current.clone());
        let (packed_sample_batch_tx, packed_sample_batch_rx) = mpsc::channel(1);
        let packed_sample_batch_tx =
            matches!(config.mode, Mode::Selfplay { .. }).then_some(packed_sample_batch_tx);
        let (stop, stopping) = oneshot::channel();
        let moves = Arc::new(AtomicU64::new(0));
        let counter = moves.clone();
        let worker = thread::Builder::new()
            .name("chess-engine".into())
            .spawn(move || {
                tokio::runtime::Runtime::new()?.block_on(async move {
                    tokio::select! {
                        _ = stopping => Ok(Vec::new()),
                        result = run_counted(config, current, previous, packed_sample_batch_tx, counter) => result,
                    }
                })
            })?;
        Ok(Self {
            moves,
            batches: Mutex::new(batches),
            packed_sample_batch_rx: Mutex::new(packed_sample_batch_rx),
            stop: Mutex::new(Some(stop)),
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn next_batch(&self) -> Option<ExpandedInferenceBatch> {
        self.batches.lock().unwrap().blocking_recv()
    }

    pub fn moves_played(&self) -> u64 {
        self.moves.load(Ordering::Relaxed)
    }

    pub fn try_samples(&self) -> Result<Option<Vec<u8>>> {
        match self.packed_sample_batch_rx.lock().unwrap().try_recv() {
            Ok(frame) => Ok(Some(frame)),
            Err(mpsc::error::TryRecvError::Empty) => Ok(None),
            Err(mpsc::error::TryRecvError::Disconnected) => {
                self.result()?;
                anyhow::bail!("selfplay ended unexpectedly")
            }
        }
    }

    pub fn next_samples(&self) -> Option<Vec<u8>> {
        self.packed_sample_batch_rx.lock().unwrap().blocking_recv()
    }

    /// 接收完批次后调用，一次性取出评估结果。
    pub fn result(&self) -> Result<Vec<GameResult>> {
        let mut worker = self.worker.lock().unwrap();
        match worker.take() {
            Some(handle) => handle
                .join()
                .map_err(|_| anyhow::anyhow!("engine thread panicked"))?,
            None => Ok(vec![]),
        }
    }

    pub fn stop(&self) -> Result<()> {
        if let Some(stop) = self.stop.lock().unwrap().take() {
            let _ = stop.send(());
        }
        self.result().map(drop)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
