use std::path::Path;

use anyhow::{Context, Result, ensure};
use engine::{
    constants::{ACTION_SPACE_SIZE, NO_CAPTURE_DRAW_PLIES, PIECE_TYPE_COUNT},
    inference::{EncodedPosition, Evaluation, Evaluator},
    position::{CHANNELS, HEIGHT, HISTORY, SQUARES, WIDTH},
};
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::TensorRef,
};

pub const INPUT_CHANNELS: usize = HISTORY * PIECE_TYPE_COUNT + 2;
pub const INPUT_LEN: usize = INPUT_CHANNELS * SQUARES;

/// 将 `EncodedPosition` 展开为网络输入 `[1, 100, 10, 9]`（NCHW，与 `src/position.py` 一致）。
pub fn encode_features(request: &EncodedPosition, out: &mut [f32; INPUT_LEN]) -> Result<()> {
    let mut state = [0i8; CHANNELS * SQUARES];
    request.write_state(&mut state).map_err(anyhow::Error::msg)?;
    state_to_features(&state, out);
    Ok(())
}

pub fn state_to_features(state: &[i8; CHANNELS * SQUARES], out: &mut [f32; INPUT_LEN]) {
    out.fill(0.0);

    for frame in 0..HISTORY {
        let plane = &state[frame * SQUARES..(frame + 1) * SQUARES];
        for (sq, &piece_id) in plane.iter().enumerate() {
            if (1..=PIECE_TYPE_COUNT as i8).contains(&piece_id) {
                let channel = frame * PIECE_TYPE_COUNT + (piece_id as usize - 1);
                out[channel * SQUARES + sq] = 1.0;
            }
        }
    }

    let side = state[HISTORY * SQUARES] as f32;
    let side_offset = (HISTORY * PIECE_TYPE_COUNT) * SQUARES;
    out[side_offset..side_offset + SQUARES].fill(side);

    let no_capture = state[(HISTORY + 1) * SQUARES] as f32 / NO_CAPTURE_DRAW_PLIES as f32;
    let nc_offset = (HISTORY * PIECE_TYPE_COUNT + 1) * SQUARES;
    out[nc_offset..nc_offset + SQUARES].fill(no_capture);
}

fn softmax_slice(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&x| (x - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for v in &mut exps {
            *v /= sum;
        }
    } else {
        let uniform = 1.0 / logits.len() as f32;
        exps.fill(uniform);
    }
    exps
}

pub struct OnnxEvaluator {
    _env: ort::environment::Environment,
    session: Session,
    device_label: String,
    scratch: Box<[f32; INPUT_LEN]>,
}

fn ort_err<R>(context: &str, err: ort::Error<R>) -> anyhow::Error {
    anyhow::anyhow!("{context}: {err}")
}

impl OnnxEvaluator {
    pub fn load(model_path: &Path, use_cuda: bool, threads: usize) -> Result<Self> {
        let env = ort::init()
            .with_name("chinese-chess-play")
            .build()
            .map_err(|e| ort_err("init ONNX Runtime environment", e))?;

        let mut builder = Session::builder(&env)
            .map_err(|e| ort_err("create ONNX Runtime session builder", e))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| ort_err("set ONNX optimization level", e))?;

        if threads > 0 {
            builder = builder
                .with_intra_threads(threads)
                .map_err(|e| ort_err("set ONNX intra-op threads", e))?;
        }

        let device_label = if use_cuda {
            #[cfg(feature = "cuda")]
            {
                use ort::ep::CUDA;
                builder = builder
                    .with_execution_providers([CUDA::default().build()])
                    .map_err(|e| ort_err("enable CUDA execution provider", e))?;
                "CUDA (ONNX Runtime)".to_string()
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("CUDA requested, but `play` was compiled without `--features cuda`");
            }
        } else {
            "CPU (ONNX Runtime)".to_string()
        };

        let mut session = builder
            .commit_from_file(model_path)
            .map_err(|e| ort_err(&format!("load ONNX model from {}", model_path.display()), e))?;

        // Warmup once so the first user move is fast.
        let dummy = vec![0.0f32; INPUT_LEN];
        let input = TensorRef::from_array_view(([1usize, INPUT_CHANNELS, HEIGHT, WIDTH], dummy.as_slice()))
            .context("create warmup tensor")?;
        let _ = session
            .run(ort::inputs!["states" => input])
            .context("warmup ONNX model")?;

        Ok(Self {
            _env: env,
            session,
            device_label,
            scratch: Box::new([0.0f32; INPUT_LEN]),
        })
    }

    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    pub fn evaluate_sync(&mut self, request: &EncodedPosition) -> Result<Evaluation> {
        encode_features(request, &mut self.scratch)?;
        let input = TensorRef::from_array_view((
            [1usize, INPUT_CHANNELS, HEIGHT, WIDTH],
            self.scratch.as_slice(),
        ))
        .context("build ONNX input tensor")?;

        let outputs = self
            .session
            .run(ort::inputs!["states" => input])
            .context("run ONNX inference")?;

        let (_, policy_logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .context("extract policy_logits tensor")?;
        let (_, wdl_logits) = outputs[1]
            .try_extract_tensor::<f32>()
            .context("extract wdl_logits tensor")?;

        ensure!(
            policy_logits.len() == ACTION_SPACE_SIZE,
            "unexpected policy_logits size: {}",
            policy_logits.len()
        );
        ensure!(
            wdl_logits.len() == 3,
            "unexpected wdl_logits size: {}",
            wdl_logits.len()
        );

        let wdl = softmax_slice(wdl_logits);
        let value = wdl[0] - wdl[2];

        let legal_logits: Vec<f32> = request
            .legal_moves
            .iter()
            .map(|&a| policy_logits[usize::from(a)])
            .collect();
        let legal_action_prob = softmax_slice(&legal_logits);

        Ok(Evaluation {
            value,
            legal_action_prob,
        })
    }
}

/// 通过 `std::sync::Mutex` 适配 `Evaluator` trait（`evaluate(&self, ...)`）。
pub struct MutexEvaluator<'a>(pub &'a std::sync::Mutex<OnnxEvaluator>);

impl Evaluator for MutexEvaluator<'_> {
    async fn evaluate(&self, request: EncodedPosition) -> Result<Evaluation> {
        let mut guard = self
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("evaluator mutex poisoned"))?;
        guard.evaluate_sync(&request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_to_features_matches_python_layout() {
        let mut state = [0i8; CHANNELS * SQUARES];
        // Frame 0: piece 1 at square 0, piece 14 at square 89
        state[0] = 1;
        state[89] = 14;
        // Frame 2: piece 5 at square 10
        state[2 * SQUARES + 10] = 5;
        // Side to move = -1 (Red)
        state[HISTORY * SQUARES..HISTORY * SQUARES + SQUARES].fill(-1);
        // No capture plies = 60
        state[(HISTORY + 1) * SQUARES..(HISTORY + 1) * SQUARES + SQUARES].fill(60);

        let mut features = [0.0f32; INPUT_LEN];
        state_to_features(&state, &mut features);

        assert_eq!(features[0], 1.0);
        assert_eq!(features[13 * SQUARES + 89], 1.0);
        assert_eq!(features[(2 * 14 + 4) * SQUARES + 10], 1.0);
        assert_eq!(features[98 * SQUARES], -1.0);
        assert_eq!(features[98 * SQUARES + 89], -1.0);
        assert!((features[99 * SQUARES] - 0.5).abs() < 1e-6);
        assert!((features[99 * SQUARES + 89] - 0.5).abs() < 1e-6);
    }
}
