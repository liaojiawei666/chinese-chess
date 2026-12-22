use super::SelfplayConfig;
use crate::inference::Inference;

use std::{
    sync::{Arc, Mutex},
    thread,
};

use anyhow::{Result, bail, ensure};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinSet,
};

use super::{
    stats::{SelfplayStats, SelfplayStatsSnapshot},
    worker::selfplay_worker,
};

/// 自对弈引擎：通过后台线程运行自对弈，向调用方提供推理批次和训练样本。
pub struct SelfplayEngine {
    inference: Arc<Inference>,
    samples: Mutex<SampleQueue>,
    stats: Arc<SelfplayStats>,
    stop_tx: Mutex<Option<oneshot::Sender<()>>>,
    engine_thread: Mutex<Option<thread::JoinHandle<Result<()>>>>,
}

impl SelfplayEngine {
    /// # Safety
    /// 调用方保证两块连续、已初始化的内存在引擎销毁前始终有效。
    /// 仅在获得槽位至交还槽位之间访问，交还前必须完成异步传输。
    pub unsafe fn start(
        config: SelfplayConfig,
        input: *mut [u8],
        output: *mut [u8],
    ) -> Result<Self> {
        ensure!(
            config.num_parallel_games > 0 && config.inference.max_batch_size > 0,
            "parallel games and max_batch_size must be positive"
        );
        ensure!(
            config.game_queue_capacity > 0,
            "game queue capacity must be positive"
        );

        // SAFETY: 调用方保证内存有效，析构时先停止并等待组批任务。
        let (inference, evaluator) = unsafe { Inference::create(config.inference, input, output)? };
        let inference_task = inference.clone().run();
        let (game_tx, game_rx) = mpsc::channel(config.game_queue_capacity);
        let (stop_tx, stop_rx) = oneshot::channel();
        let stats = Arc::new(SelfplayStats::default());
        let task_stats = stats.clone();

        let engine_thread = thread::Builder::new()
            .name("selfplay-engine".into())
            .spawn(move || {
                let runtime = tokio::runtime::Runtime::new()?;
                runtime.block_on(async move {
                    let mut tasks = JoinSet::new();
                    tasks.spawn(inference_task);
                    for id in 0..config.num_parallel_games {
                        tasks.spawn(selfplay_worker(
                            id,
                            evaluator.clone(),
                            game_tx.clone(),
                            config.player,
                            config.policy,
                            task_stats.clone(),
                        ));
                    }
                    drop((game_tx, evaluator));
                    let result = tokio::select! {
                        _ = stop_rx => Ok(()),
                        exit = tasks.join_next() => match exit {
                            Some(Err(err)) => Err(err.into()),
                            Some(Ok(Err(err))) => Err(err),
                            _ => Err(anyhow::anyhow!("engine task exited unexpectedly")),
                        }
                    };
                    tasks.shutdown().await;
                    result
                })
            })?;

        Ok(Self {
            inference,
            samples: Mutex::new(SampleQueue::new(game_rx)),
            stats,
            stop_tx: Mutex::new(Some(stop_tx)),
            engine_thread: Mutex::new(Some(engine_thread)),
        })
    }

    pub fn inference(&self) -> &Inference {
        &self.inference
    }

    /// 非阻塞地取出至多 max_samples 条样本，队列暂时为空时返回 None。
    pub fn try_samples(&self, max_samples: usize) -> Result<Option<Vec<Vec<u8>>>> {
        ensure!(max_samples > 0, "max_samples must be positive");
        let mut samples = self.samples.lock().unwrap();
        let rows = samples.pull(max_samples);
        if !rows.is_empty() {
            return Ok(Some(rows));
        }
        if samples.games.is_closed() && samples.games.is_empty() {
            drop(samples);
            self.join_engine_thread()?;
            bail!("selfplay ended unexpectedly");
        }
        Ok(None)
    }

    pub fn stats(&self) -> SelfplayStatsSnapshot {
        self.stats.snapshot()
    }

    fn join_engine_thread(&self) -> Result<()> {
        match self.engine_thread.lock().unwrap().take() {
            Some(engine_thread) => engine_thread
                .join()
                .map_err(|_| anyhow::anyhow!("engine thread panicked"))?,
            None => Ok(()),
        }
    }

    pub fn stop(&self) -> Result<()> {
        if let Some(stop) = self.stop_tx.lock().unwrap().take() {
            let _ = stop.send(());
        }
        self.join_engine_thread()
    }
}

impl Drop for SelfplayEngine {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

/// 通道按整局限流，读取按样本计数。只保留当前未读完的一局。
struct SampleQueue {
    games: mpsc::Receiver<Vec<Vec<u8>>>,
    remaining: std::vec::IntoIter<Vec<u8>>,
}

impl SampleQueue {
    fn new(games: mpsc::Receiver<Vec<Vec<u8>>>) -> Self {
        Self {
            games,
            remaining: Default::default(),
        }
    }

    fn pull(&mut self, limit: usize) -> Vec<Vec<u8>> {
        let mut rows = Vec::new();
        while rows.len() < limit {
            if self.remaining.len() == 0 {
                let Ok(game) = self.games.try_recv() else {
                    break;
                };
                self.remaining = game.into_iter();
            }
            rows.extend(self.remaining.by_ref().take(limit - rows.len()));
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pull_preserves_unread_samples_across_games() {
        let (tx, rx) = mpsc::channel(2);
        let mut queue = SampleQueue::new(rx);
        assert!(queue.pull(3).is_empty());
        tx.try_send(vec![vec![1], vec![2]]).unwrap();
        tx.try_send(vec![vec![3], vec![4]]).unwrap();
        assert_eq!(queue.pull(1), [vec![1]]);
        assert_eq!(queue.pull(2), [vec![2], vec![3]]);
        assert_eq!(queue.pull(3), [vec![4]]);
        assert!(queue.pull(1).is_empty());
    }
}
