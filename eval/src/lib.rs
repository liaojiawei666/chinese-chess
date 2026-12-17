use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use engine::config::InferenceConfig;
use engine::inference::{CNNEvaluator, InferenceBatch, batcher};
use engine::player::{MctsPlayer, MctsPlayerConfig};
use engine::rule::{ChessGame, Color, GameStatus, Move};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot};
use tokio::task::{JoinHandle, JoinSet};
use tokio::time::timeout;

const EVAL_INFLIGHT_BATCHES: usize = 2;

#[derive(serde::Deserialize)]
pub struct PikafishConfig {
    pub executable: PathBuf,
    pub threads: u32,
    pub hash_mb: u32,
    pub nodes: u64,
    pub queue_capacity: usize,
}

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
    pub pikafish: PikafishConfig,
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

struct SearchRequest {
    position: String,
    reply: oneshot::Sender<Result<String>>,
}

/// 每局克隆一个发送端，共享同一个 Pikafish 进程。
#[derive(Clone)]
struct PikafishClient {
    sender: mpsc::Sender<SearchRequest>,
}

impl PikafishClient {
    async fn start(config: PikafishConfig) -> Result<(Self, JoinHandle<Result<()>>)> {
        let (sender, receiver) = mpsc::channel(config.queue_capacity);
        let engine = PikafishEngine::new(config).await?;
        let worker = tokio::spawn(engine.run(receiver));
        Ok((Self { sender }, worker))
    }

    async fn best_move(&mut self, game: &mut ChessGame) -> Result<Move> {
        ensure!(
            !game.status().is_terminal(),
            "cannot search a terminal position"
        );
        let (reply, response) = oneshot::channel();
        let request = SearchRequest {
            position: position_command(game),
            reply,
        };
        self.sender
            .send(request)
            .await
            .context("Pikafish worker stopped")?;
        let response = response.await.context("Pikafish search interrupted")??;
        let notation = response
            .split_whitespace()
            .nth(1)
            .context("missing bestmove")?;
        game.legal_moves()
            .into_iter()
            .find(|mv| mv.to_string() == notation)
            .with_context(|| format!("illegal Pikafish move: {notation}"))
    }
}

struct PikafishEngine {
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    nodes: u64,
}

impl PikafishEngine {
    async fn new(config: PikafishConfig) -> Result<Self> {
        let executable = config.executable.canonicalize()?;
        let mut child = Command::new(&executable)
            // Pikafish 默认在工作目录查找 pikafish.nnue。
            .current_dir(executable.parent().context("missing engine directory")?)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let mut engine = Self {
            stdin: child.stdin.take().context("missing Pikafish stdin")?,
            stdout: BufReader::new(child.stdout.take().context("missing Pikafish stdout")?).lines(),
            child,
            nodes: config.nodes,
        };

        engine.send("uci").await?;
        engine.read_until("uciok").await?;
        engine
            .send(&format!("setoption name Threads value {}", config.threads))
            .await?;
        engine
            .send(&format!("setoption name Hash value {}", config.hash_mb))
            .await?;
        // 每次搜索都发送完整历史，跨局共享引擎缓存。
        engine.send("ucinewgame").await?;
        engine.send("isready").await?;
        engine.read_until("readyok").await?;
        Ok(engine)
    }

    async fn send(&mut self, command: &str) -> Result<()> {
        self.stdin
            .write_all(format!("{command}\n").as_bytes())
            .await?;
        Ok(())
    }

    async fn read_until(&mut self, keyword: &str) -> Result<String> {
        timeout(Duration::from_secs(30), async {
            while let Some(line) = self.stdout.next_line().await? {
                if line.split_whitespace().next() == Some(keyword) {
                    return Ok(line);
                }
            }
            bail!("Pikafish closed stdout while waiting for {keyword}")
        })
        .await
        .with_context(|| format!("Pikafish timed out waiting for {keyword}"))?
    }

    async fn run(mut self, mut receiver: mpsc::Receiver<SearchRequest>) -> Result<()> {
        while let Some(request) = receiver.recv().await {
            if request.reply.is_closed() {
                continue;
            }
            // 即使请求方中途取消，也要读完本次 bestmove，避免串到下一局。
            let result = self.search(&request.position).await;
            let failed = result.is_err();
            let _ = request.reply.send(result);
            if failed {
                bail!("Pikafish search failed, stopping worker");
            }
        }
        self.send("quit").await?;
        timeout(Duration::from_secs(5), self.child.wait()).await??;
        Ok(())
    }

    async fn search(&mut self, position: &str) -> Result<String> {
        self.send(position).await?;
        self.send(&format!("go nodes {}", self.nodes)).await?;
        self.read_until("bestmove").await
    }
}

fn position_command(game: &ChessGame) -> String {
    let mut command = match game.initial_fen() {
        None => String::from("position startpos"),
        Some(fen) => {
            let mut fields = fen.split_whitespace();
            let board = fields
                .next()
                .unwrap()
                .replace('H', "N")
                .replace('h', "n")
                .replace('E', "B")
                .replace('e', "b");
            let side = if fields.next() == Some("b") { "b" } else { "w" };
            let no_capture = fields.nth(2).unwrap_or("0");
            let fullmove = fields.next().unwrap_or("1");
            format!("position fen {board} {side} - - {no_capture} {fullmove}")
        }
    };
    for (index, mv) in game.moves().enumerate() {
        if index == 0 {
            command.push_str(" moves");
        }
        write!(command, " {mv}").unwrap();
    }
    command
}

async fn play_case(
    index: usize,
    case: EvalCase,
    mut model: MctsPlayer<CNNEvaluator>,
    mut pikafish: PikafishClient,
    move_limit_loss: bool,
) -> Result<(usize, EvalGameResult)> {
    let mut game = ChessGame::from_fen(&case.fen).map_err(anyhow::Error::msg)?;
    for _ in 0..case.max_moves {
        if game.status().is_terminal() {
            break;
        }
        let mv = if game.board().side_to_move() == case.model_side {
            model.select_move(&mut game).await?
        } else {
            pikafish.best_move(&mut game).await?
        };
        game.apply_move(mv)
            .map_err(|err| anyhow::anyhow!("eval case {index} played {mv:?}: {err:?}"))?;
        model.apply_move(mv);
    }

    let (value, reason) = match game.status() {
        GameStatus::Win { winner, reason } => {
            let value = if winner == case.model_side { 1 } else { -1 };
            (value, reason.as_str())
        }
        GameStatus::Draw { reason } => (0, reason.as_str()),
        GameStatus::Ongoing => {
            let value = if move_limit_loss { -1 } else { 0 };
            (value, "move_limit")
        }
    };
    let moves = game.moves().map(|mv| mv.to_string()).collect();
    Ok((
        index,
        EvalGameResult {
            value,
            reason,
            moves,
        },
    ))
}

async fn run_cases(
    parallel_games: usize,
    player_cfg: MctsPlayerConfig,
    evaluator: CNNEvaluator,
    pikafish: PikafishClient,
    cases: Vec<EvalCase>,
    move_limit_loss: bool,
) -> Result<Vec<EvalGameResult>> {
    let mut games = JoinSet::new();
    let mut results = Vec::with_capacity(cases.len());
    results.resize_with(cases.len(), EvalGameResult::default);
    let mut pending = cases.into_iter().enumerate();
    loop {
        while games.len() < parallel_games {
            let Some((index, case)) = pending.next() else {
                break;
            };
            let model = MctsPlayer::new(evaluator.clone(), player_cfg);
            games.spawn(play_case(
                index,
                case,
                model,
                pikafish.clone(),
                move_limit_loss,
            ));
        }
        let Some(result) = games.join_next().await else {
            break;
        };
        let (index, value) = result??;
        results[index] = value;
    }
    Ok(results)
}

/// 离线评估引擎：并发对局模型与 Pikafish，复用单模型推理批处理通道。
pub struct EvalEngine {
    batches: Mutex<mpsc::Receiver<InferenceBatch>>,
    stop: Mutex<Option<oneshot::Sender<()>>>,
    worker: Mutex<Option<thread::JoinHandle<Result<Vec<EvalGameResult>>>>>,
}

impl EvalEngine {
    pub fn start(config: EvalConfig) -> Result<Self> {
        ensure!(
            config.num_parallel_games > 0 && config.inference.batch_size > 0,
            "parallel games and batch size must be positive"
        );
        ensure!(config.pikafish.queue_capacity > 0, "empty Pikafish queue");

        let (batch_tx, batch_rx) = mpsc::channel(EVAL_INFLIGHT_BATCHES);
        let (stop_tx, stop_rx) = oneshot::channel();
        let worker = thread::Builder::new()
            .name("eval-engine".into())
            .spawn(move || {
                let rt = tokio::runtime::Runtime::new()?;
                rt.block_on(async move {
                    let run = async move {
                        let (evaluator, batches) =
                            batcher(&config.inference, EVAL_INFLIGHT_BATCHES, batch_tx);
                        let (pikafish, pikafish_worker) =
                            PikafishClient::start(config.pikafish).await?;
                        let games = run_cases(
                            config.num_parallel_games,
                            config.player,
                            evaluator,
                            pikafish,
                            config.cases,
                            config.move_limit_loss,
                        );
                        let (results, _) = tokio::try_join!(games, batches)?;
                        pikafish_worker.await??;
                        Ok(results)
                    };

                    tokio::select! {
                        _ = stop_rx => Ok(Vec::new()),
                        result = run => result,
                    }
                })
            })?;

        Ok(Self {
            batches: Mutex::new(batch_rx),
            stop: Mutex::new(Some(stop_tx)),
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn next_batch(&self) -> Option<InferenceBatch> {
        self.batches.lock().unwrap().blocking_recv()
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

#[cfg(feature = "python")]
mod bindings {
    use std::sync::Mutex;

    use engine::{
        inference::{BatchResponder, InferenceBatch},
        position::{CHANNELS, HEIGHT, WIDTH},
    };
    use numpy::{IntoPyArray, PyArray1, PyArray4, PyArrayMethods, PyReadonlyArray1};
    use pyo3::{
        exceptions::{PyRuntimeError, PyValueError},
        prelude::*,
    };

    use super::{EvalConfig, EvalEngine};

    fn runtime(error: anyhow::Error) -> PyErr {
        PyRuntimeError::new_err(error.to_string())
    }

    #[pyclass(name = "Batch")]
    pub(super) struct PyBatch {
        #[pyo3(get)]
        states: Py<PyArray4<i8>>,
        #[pyo3(get)]
        action_ids: Py<PyArray1<u16>>,
        #[pyo3(get)]
        action_offsets: Py<PyArray1<u32>>,
        responder: Mutex<Option<BatchResponder>>,
    }

    impl PyBatch {
        fn from_native(py: Python<'_>, batch: InferenceBatch) -> PyResult<Self> {
            let n = batch.response.size();
            Ok(Self {
                states: batch
                    .states
                    .into_pyarray(py)
                    .reshape([n, CHANNELS, HEIGHT, WIDTH])?
                    .unbind(),
                action_ids: batch.actions.into_pyarray(py).unbind(),
                action_offsets: batch.response.offsets.clone().into_pyarray(py).unbind(),
                responder: Mutex::new(Some(batch.response)),
            })
        }
    }

    #[pymethods]
    impl PyBatch {
        fn complete(
            &self,
            values: PyReadonlyArray1<'_, f32>,
            probabilities: PyReadonlyArray1<'_, f32>,
        ) -> PyResult<()> {
            let values = values
                .as_slice()
                .map_err(|_| PyValueError::new_err("values must be contiguous"))?;
            let probabilities = probabilities
                .as_slice()
                .map_err(|_| PyValueError::new_err("probabilities must be contiguous"))?;

            let mut guard = self.responder.lock().unwrap();
            let responder = guard
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("inference batch already completed"))?;
            if values.len() != responder.size() || probabilities.len() != responder.action_count()
            {
                return Err(PyValueError::new_err("invalid inference response length"));
            }
            let responder = guard.take().unwrap();
            responder
                .complete(values, probabilities)
                .map_err(|e| PyValueError::new_err(e.to_string()))
        }
    }

    #[pyclass(name = "Eval")]
    pub(super) struct PyEval {
        engine: EvalEngine,
    }

    #[pymethods]
    impl PyEval {
        #[new]
        fn new(config: &Bound<'_, PyAny>) -> PyResult<Self> {
            let text: String = config
                .py()
                .import("json")?
                .call_method1("dumps", (config,))?
                .extract()?;
            let config: EvalConfig =
                serde_json::from_str(&text).map_err(|e| PyValueError::new_err(e.to_string()))?;
            let engine = EvalEngine::start(config).map_err(runtime)?;
            Ok(Self { engine })
        }

        fn next_inference_batch(&self, py: Python<'_>) -> PyResult<Option<PyBatch>> {
            let Some(batch) = py.detach(|| self.engine.next_batch()) else {
                return Ok(None);
            };
            PyBatch::from_native(py, batch).map(Some)
        }

        fn stop(&self, py: Python<'_>) -> PyResult<()> {
            py.detach(|| self.engine.stop()).map_err(runtime)
        }

        fn result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            let games = py.detach(|| self.engine.result()).map_err(runtime)?;
            let text =
                serde_json::to_string(&games).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            py.import("json")?.call_method1("loads", (text,))
        }
    }

    #[pyo3::pymodule]
    fn chess_eval(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<PyEval>()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::rule::Square;

    #[test]
    fn position_command_tracks_moves_and_maps_fen_pieces() {
        let mut game = ChessGame::start_pos();
        assert_eq!(position_command(&game), "position startpos");
        for row in [7, 2] {
            game.apply_move(Move::new(Square::new(7, row), Square::new(4, row)))
                .unwrap();
        }
        assert_eq!(
            position_command(&game),
            "position startpos moves h2e2 h7e7"
        );
        game.undo_move();
        assert_eq!(position_command(&game), "position startpos moves h2e2");

        let fen_game =
            ChessGame::from_fen("3ak4/9/4e4/9/9/9/9/4E4/9/3HK4 b - - 3 12").unwrap();
        assert_eq!(
            position_command(&fen_game),
            "position fen 3ak4/9/4b4/9/9/9/9/4B4/9/3NK4 b - - 3 12"
        );
    }

    #[test]
    fn eval_config_roundtrips_json() {
        let config: EvalConfig = serde_json::from_value(serde_json::json!({
            "num_parallel_games": 4,
            "move_limit_loss": true,
            "inference": {"batch_size": 8, "timeout_ms": 1},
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
                "executable": "pikafish/Pikafish-Linux-x86-64-universal",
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
        assert_eq!(config.pikafish.nodes, 1000);
    }
}
