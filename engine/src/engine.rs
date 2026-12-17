use std::{
    sync::{Arc, Mutex},
    thread,
};

use anyhow::{Result, bail, ensure};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinSet,
};

use crate::{
    config::SelfplayConfig,
    inference::{InferenceBatch, batcher},
    selfplay::{pack_and_send_sample_batches, selfplay_worker},
    stats::{SelfplayStats, SelfplayStatsSnapshot},
};

const SELFPLAY_INFLIGHT_BATCHES: usize = 2;

/// 自对弈引擎：后台 Tokio 线程并发跑局，同步暴露推理批次和打包样本流。
pub struct SelfplayEngine {
    batches: Mutex<mpsc::Receiver<InferenceBatch>>,
    samples: Mutex<mpsc::Receiver<Vec<u8>>>,
    stats: Arc<SelfplayStats>,
    stop: Mutex<Option<oneshot::Sender<()>>>,
    worker: Mutex<Option<thread::JoinHandle<Result<()>>>>,
}

impl SelfplayEngine {
    pub fn start(config: SelfplayConfig) -> Result<Self> {
        ensure!(
            config.num_parallel_games > 0 && config.inference.batch_size > 0,
            "parallel games and batch size must be positive"
        );
        ensure!(
            config.game_queue_capacity > 0 && config.train_sample_batch_size > 0,
            "empty sample queue or batch"
        );

        let (batch_tx, batch_rx) = mpsc::channel(SELFPLAY_INFLIGHT_BATCHES);
        let (sample_tx, sample_rx) = mpsc::channel(1);
        let (stop_tx, stop_rx) = oneshot::channel();
        let stats = Arc::new(SelfplayStats::default());
        let worker_stats = stats.clone();

        let worker = thread::Builder::new()
            .name("selfplay-engine".into())
            .spawn(move || {
                let rt = tokio::runtime::Runtime::new()?;
                rt.block_on(async move {
                    let run = async move {
                        let (evaluator, batches) =
                            batcher(&config.inference, SELFPLAY_INFLIGHT_BATCHES, batch_tx);
                        let (game_tx, game_rx) = mpsc::channel(config.game_queue_capacity);
                        let mut workers = JoinSet::new();
                        for id in 0..config.num_parallel_games {
                            workers.spawn(selfplay_worker(
                                id,
                                evaluator.clone(),
                                game_tx.clone(),
                                config.player,
                                worker_stats.clone(),
                            ));
                        }
                        drop((game_tx, evaluator));

                        let result = tokio::select! {
                            res = pack_and_send_sample_batches(sample_tx, game_rx, config.train_sample_batch_size) => res.map_err(Into::into),
                            res = batches => res,
                            worker = workers.join_next() => match worker {
                                Some(Err(err)) => Err(err.into()),
                                Some(Ok(Err(err))) => Err(err),
                                _ => Err(anyhow::anyhow!("self-play worker stopped unexpectedly")),
                            }
                        };
                        workers.shutdown().await;
                        result
                    };

                    tokio::select! {
                        _ = stop_rx => Ok(()),
                        result = run => result,
                    }
                })
            })?;

        Ok(Self {
            batches: Mutex::new(batch_rx),
            samples: Mutex::new(sample_rx),
            stats,
            stop: Mutex::new(Some(stop_tx)),
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn next_batch(&self) -> Option<InferenceBatch> {
        self.batches.lock().unwrap().blocking_recv()
    }

    pub fn try_samples(&self) -> Result<Option<Vec<u8>>> {
        match self.samples.lock().unwrap().try_recv() {
            Ok(frame) => Ok(Some(frame)),
            Err(mpsc::error::TryRecvError::Empty) => Ok(None),
            Err(mpsc::error::TryRecvError::Disconnected) => {
                self.join()?;
                bail!("selfplay ended unexpectedly")
            }
        }
    }

    pub fn games_played(&self) -> u64 {
        self.stats.games_played()
    }

    pub fn moves_played(&self) -> u64 {
        self.stats.moves_played()
    }

    pub fn stats(&self) -> SelfplayStatsSnapshot {
        self.stats.snapshot()
    }

    fn join(&self) -> Result<()> {
        match self.worker.lock().unwrap().take() {
            Some(worker) => worker
                .join()
                .map_err(|_| anyhow::anyhow!("engine thread panicked"))?,
            None => Ok(()),
        }
    }

    pub fn stop(&self) -> Result<()> {
        if let Some(stop) = self.stop.lock().unwrap().take() {
            let _ = stop.send(());
        }
        self.join()
    }
}

impl Drop for SelfplayEngine {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.lock().unwrap().take() {
            let _ = stop.send(());
        }
        if let Some(worker) = self.worker.lock().unwrap().take() {
            let _ = worker.join();
        }
    }
}
