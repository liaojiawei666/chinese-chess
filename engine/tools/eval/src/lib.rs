#[cfg(feature = "python")]
mod bindings;
mod game;
mod pikafish;

use anyhow::{Result, ensure};
use engine::inference::{BatchEvaluator, Inference, InferenceConfig};
use engine::player::MctsPlayerConfig;
use engine::rule::Color;
use game::{Opponent, run_cases};
use pikafish::PikafishClient;
pub use pikafish::PikafishConfig;
use std::sync::{Arc, Mutex};
use std::thread;
use tokio::sync::oneshot;
use tokio::task::JoinSet;

#[derive(serde::Deserialize)]
pub struct EvalCase {
    pub fen: String,
    pub model_side: Color,
    pub max_moves: usize,
}

#[derive(serde::Deserialize)]
pub struct EvalConfig {
    pub num_parallel_games: usize,
    pub player: MctsPlayerConfig,
    pub inference: InferenceConfig,
    pub pikafish: Option<PikafishConfig>,
    pub cases: Vec<EvalCase>,
    #[serde(default)]
    pub move_limit_loss: bool,
}

#[derive(Default, serde::Serialize)]
pub struct EvalGameResult {
    pub value: i8,
    pub reason: &'static str,
    pub moves: Vec<String>,
}

async fn play(config: EvalConfig, evaluators: Vec<BatchEvaluator>) -> Result<Vec<EvalGameResult>> {
    let mut models = evaluators.into_iter();
    let model = models.next().unwrap();
    let (opponent, worker) = if let Some(cfg) = config.pikafish {
        let (client, worker) = PikafishClient::start(cfg).await?;
        (Opponent::Pikafish(client), Some(worker))
    } else {
        (Opponent::Model(models.next().unwrap()), None)
    };
    let results = run_cases(
        config.num_parallel_games,
        config.player,
        model,
        opponent,
        config.cases,
        config.move_limit_loss,
    )
    .await?;
    if let Some(worker) = worker {
        worker.await??;
    }
    Ok(results)
}

type Memory = (*mut [u8], *mut [u8]);

pub struct EvalEngine {
    services: Vec<Arc<Inference>>,
    stop: Mutex<Option<oneshot::Sender<()>>>,
    worker: Mutex<Option<thread::JoinHandle<Result<Vec<EvalGameResult>>>>>,
}

impl EvalEngine {
    /// # Safety
    /// 每个模型独占一对缓冲区，所有内存必须在引擎销毁前有效，遵守 Inference 的槽位交接约定。
    pub unsafe fn start(config: EvalConfig, buffers: &[Memory]) -> Result<Self> {
        ensure!(config.num_parallel_games > 0, "empty game queue");
        ensure!(
            buffers.len() == if config.pikafish.is_some() { 1 } else { 2 },
            "incorrect model count"
        );
        if let Some(p) = &config.pikafish {
            ensure!(
                p.queue_capacity > 0 && p.nodes > 0 && p.threads > 0,
                "invalid Pikafish settings"
            );
        }
        let mut services = Vec::new();
        let mut evaluators = Vec::new();
        for &(input, output) in buffers {
            // SAFETY: 调用方保证所有缓冲区独立且在引擎销毁前有效。
            let (service, eval) = unsafe { Inference::create(config.inference, input, output)? };
            services.push(service);
            evaluators.push(eval);
        }
        // 先建立退出保护，即使运行时初始化失败也能唤醒所有 Python 消费者。
        let tasks: Vec<_> = services.iter().cloned().map(Inference::run).collect();
        let (stop_tx, stop_rx) = oneshot::channel();
        let worker = thread::Builder::new().name("eval-engine".into()).spawn(move || {
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(async move {
                let mut batches = JoinSet::new();
                for task in tasks { batches.spawn(task); }
                let games = play(config, evaluators);
                let drain = async {
                    while let Some(result) = batches.join_next().await { result??; }
                    Ok(())
                };
                tokio::select! {
                    _ = stop_rx => Ok(Vec::new()),
                    result = async { tokio::try_join!(games, drain) } => result.map(|(games,())|games),
                }
            })
        })?;
        Ok(Self {
            services,
            stop: Mutex::new(Some(stop_tx)),
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn inference(&self, index: usize) -> &Inference {
        &self.services[index]
    }

    pub fn result(&self) -> Result<Vec<EvalGameResult>> {
        match self.worker.lock().unwrap().take() {
            Some(worker) => worker
                .join()
                .map_err(|_| anyhow::anyhow!("eval thread panicked"))?,
            None => Ok(Vec::new()),
        }
    }

    pub fn stop(&self) -> Result<()> {
        if let Some(stop) = self.stop.lock().unwrap().take() {
            let _ = stop.send(());
        }
        self.result().map(|_| ())
    }
}

impl Drop for EvalEngine {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.lock().unwrap().take() {
            let _ = stop.send(());
        }
        if let Some(worker) = self.worker.lock().unwrap().take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eval_config_roundtrips_json() {
        let config: EvalConfig = serde_json::from_value(serde_json::json!({
            "num_parallel_games": 4,
            "move_limit_loss": true,
            "inference": {"max_batch_size": 8, "timeout_ms": 1, "input_slots": 2, "output_slots": 2},
            "player": {
                "num_simulations": 16,
                "fast_simulations": 16,
                "full_search_prob": 1.0,
                "c_puct": 1.5,
                "dirichlet_alpha": 0.15,
                "dirichlet_fraction": 0.0,
                "temperature": 0.0
            },
            "pikafish": {
                "executable": "assets/pikafish/Pikafish-Linux-x86-64-universal",
                "threads": 1,
                "hash_mb": 16,
                "nodes": 1000,
                "queue_capacity": 8
            },
            "cases": [{
                "fen": "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w",
                "model_side": "red",
                "max_moves": 20
            }]
        }))
        .unwrap();
        assert_eq!(config.num_parallel_games, 4);
        assert!(config.move_limit_loss);
        assert_eq!(config.cases[0].model_side, Color::Red);
        assert_eq!(config.pikafish.unwrap().nodes, 1000);
    }
}
