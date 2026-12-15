set positional-arguments
# Chinese Chess AlphaZero — Build & Run Recipes
# Usage: just <recipe> [config=config.json]

config := "config.json"

# Rust 端 onnxruntime 走 GPU 时，运行时需要能找到 CUDA/cuDNN。
# 复用 trainer venv 里 torch 自带的 nvidia-* 库，避免单独安装 CUDA Toolkit。
cuda_ld := justfile_directory() / "trainer/.venv/lib/python*/site-packages/nvidia/*/lib"

# ── Full Pipeline ──

# Start the trainer and the Rust selfplay process with Python inference.
train *args: build-decoder
    cargo build --release -p engine
    cd trainer && uv run python src/main.py "$@"

# Build the extension against the same interpreter that runs inference.
build-decoder: sync
    #!/usr/bin/env bash
    set -euo pipefail
    python="$PWD/trainer/.venv/bin/python"
    PYO3_PYTHON="$python" cargo build --locked --release -p chess-decode
    "$python" - <<'PY'
    import shutil
    import sys
    import sysconfig
    from pathlib import Path

    library = {"linux": "libchess_decode.so", "darwin": "libchess_decode.dylib"}[sys.platform]
    destination = Path(sysconfig.get_path("platlib")) / ("chess_decode" + sysconfig.get_config_var("EXT_SUFFIX"))
    temporary = destination.with_suffix(".tmp")
    shutil.copyfile(Path("local/target/release") / library, temporary)
    temporary.replace(destination)
    PY

# 查看训练及评估指标。
tensorboard:
    cd trainer && uv run tensorboard --logdir ../local/runs

# Launch human-vs-AI GUI (reads latest model from models_dir)
play:
    #!/usr/bin/env bash
    set -euo pipefail
    export LD_LIBRARY_PATH="$(echo {{cuda_ld}} | tr ' ' ':')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # 下棋用 CPU 软件渲染（llvmpipe）即可，绕开 WSLg 默认 ZINK 找不到 Vulkan 设备的报错。
    export LIBGL_ALWAYS_SOFTWARE=1
    export GALLIUM_DRIVER=llvmpipe
    # 强制 winit 走 Wayland 后端；并去掉 DISPLAY，避免 arboard 起 X11 剪贴板线程，
    # 该线程在 WSLg 下会被 XWayland 断连(Broken pipe)从而拖垮整个事件循环。
    export WINIT_UNIX_BACKEND=wayland
    unset DISPLAY
    cargo run --release -p play_gui -- "{{config}}"

# ── Testing ──

# Run the engine and trainer tests
test:
    cargo test -p engine
    cd trainer && uv run pytest

# Run only Rust tests
test-rust:
    cargo test -p engine

# Run only Python tests
test-python:
    cd trainer && uv run pytest

# ── Build ──

# Build the training engine in release mode
build:
    cargo build -p engine --release

# Install Python dependencies
sync:
    cd trainer && uv sync --group dev

# ── Utilities ──

# Clean build artifacts
clean:
    cargo clean
    rm -rf trainer/.venv
