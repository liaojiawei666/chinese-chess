set positional-arguments
# Chinese Chess AlphaZero — Build & Run Recipes
# Usage: just <recipe>

# uv sync uses maturin to build the PyO3 extension.
train *args: sync
    .venv/bin/python train/main.py "$@"

validate *args: sync
    .venv/bin/python train/validate.py "$@"

eval *args: sync
    .venv/bin/python eval/main.py "$@"

test: test-rust test-python

test-rust:
    cargo test --locked --workspace

test-python: sync
    .venv/bin/python -m pytest

export-onnx *args:
    uv run --with onnx python scripts/export_onnx.py "$@"

play *args:
    cargo run --release -p play -- "$@"

sync:
    uv sync --locked --group dev

# ── Utilities ──

# Clean build artifacts
clean:
    cargo clean
    rm -rf .venv
