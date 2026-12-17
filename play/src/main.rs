mod evaluator;
mod game;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{Html, IntoResponse},
    routing::{get, post},
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex as AsyncMutex;

use crate::evaluator::OnnxEvaluator;

const INDEX_HTML: &str = include_str!("../web/index.html");
const DEFAULT_C_PUCT: f32 = 1.5;

#[derive(Parser, Debug)]
#[command(name = "play", about = "纯 Rust 中国象棋本地网页人机对弈服务")]
struct Args {
    /// ONNX 模型路径（由 `just export-onnx` 导出）
    #[arg(long)]
    model: PathBuf,

    /// 监听地址
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// 监听端口
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// 启用 CUDA 推理（编译时需开启 `--features cuda`）
    #[arg(long, default_value_t = false)]
    cuda: bool,

    /// ONNX Runtime CPU 线程数（0 表示自动）
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

struct AppState {
    model_name: String,
    device: String,
    /// 串行化并发搜索请求，避免多个 MCTS 同时争抢同一个 ONNX Session。
    search_lock: AsyncMutex<()>,
    evaluator: Mutex<OnnxEvaluator>,
}

#[derive(Serialize)]
struct InfoResponse {
    model: String,
    device: String,
}

#[derive(Deserialize)]
struct StateRequest {
    #[serde(default)]
    moves: Vec<String>,
}

#[derive(Deserialize)]
struct AiMoveRequest {
    #[serde(default)]
    moves: Vec<String>,
    #[serde(default = "default_simulations")]
    simulations: usize,
}

fn default_simulations() -> usize {
    512
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

fn bad_request(err: anyhow::Error) -> (StatusCode, Json<ErrorResponse>) {
    (
        StatusCode::BAD_REQUEST,
        Json(ErrorResponse {
            error: err.to_string(),
        }),
    )
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn api_info(State(state): State<Arc<AppState>>) -> Json<InfoResponse> {
    Json(InfoResponse {
        model: state.model_name.clone(),
        device: state.device.clone(),
    })
}

async fn api_state(Json(req): Json<StateRequest>) -> impl IntoResponse {
    match game::inspect_game(&req.moves) {
        Ok(view) => Ok(Json(view)),
        Err(err) => Err(bad_request(err)),
    }
}

async fn api_ai_move(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AiMoveRequest>,
) -> impl IntoResponse {
    let sims = req.simulations.clamp(16, 8192);
    let _guard = state.search_lock.lock().await;
    let state_clone = state.clone();
    let moves = req.moves;

    let result = tokio::task::spawn_blocking(move || {
        let rt = tokio::runtime::Builder::new_current_thread().build()?;
        rt.block_on(game::search_move(
            &moves,
            sims,
            DEFAULT_C_PUCT,
            &state_clone.evaluator,
        ))
    })
    .await;

    match result {
        Ok(Ok(view)) => Ok(Json(view)),
        Ok(Err(err)) => Err(bad_request(err)),
        Err(err) => Err(bad_request(anyhow::anyhow!("search task failed: {err}"))),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,ort=warn".into()),
        )
        .init();

    let args = Args::parse();
    let evaluator = OnnxEvaluator::load(&args.model, args.cuda, args.threads)?;
    let device = evaluator.device_label().to_string();
    let model_name = args
        .model
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.onnx")
        .to_string();

    let state = Arc::new(AppState {
        model_name,
        device: device.clone(),
        search_lock: AsyncMutex::new(()),
        evaluator: Mutex::new(evaluator),
    });

    let app = Router::new()
        .route("/", get(index))
        .route("/api/info", get(api_info))
        .route("/api/state", post(api_state))
        .route("/api/ai_move", post(api_ai_move))
        .with_state(state);

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .context("invalid host or port")?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind {addr}"))?;

    println!(
        "Chinese Chess Web UI running at http://{addr} (model={}, device={device})",
        args.model.display()
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .context("serve HTTP")?;

    Ok(())
}
