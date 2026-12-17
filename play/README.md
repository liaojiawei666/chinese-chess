# play

纯 Rust 实现的中国象棋本地网页人机对弈服务，直接复用 `engine` crate 的规则引擎与 MCTS，使用 ONNX Runtime (`ort`) 运行模型推理，不依赖 Python 或 PyO3。

## 1. 导出 ONNX 模型

先在仓库根目录把 PyTorch 权重（`.pt`）导出为 `.onnx`：

```bash
just export-onnx local/runs/main128x10-v1/model.pt local/runs/main128x10-v1/model.onnx
```

## 2. 启动对弈服务

```bash
just play --model local/runs/main128x10-v1/model.onnx
```

或直接通过 Cargo 运行：

```bash
cargo run --release -p play -- --model local/runs/main128x10-v1/model.onnx --host 0.0.0.0 --port 8080
```

如需启用 CUDA 加速推理：

```bash
cargo run --release -p play --features cuda -- --model local/runs/main128x10-v1/model.onnx --cuda
```

启动后在浏览器打开 `http://127.0.0.1:8080`。

## WSL 访问端口放行（Windows PowerShell 管理员）

```powershell
New-NetFirewallRule -DisplayName "Chess Web 8080" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow
New-NetFirewallHyperVRule -Name "WSL-Chess-8080" -DisplayName "WSL Chess 8080" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8080 -Action Allow
```
