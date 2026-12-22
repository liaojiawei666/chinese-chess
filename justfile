set positional-arguments
# Chinese Chess AlphaZero — Build & Run Recipes
# Usage: just <recipe>

# uv sync uses maturin to build the PyO3 extension.
train *args: sync
    .venv/bin/python train/main.py "$@"

validate *args: sync
    PYTHONPATH=train .venv/bin/python -m training.validation "$@"

eval *args:
    uv sync --locked --group eval
    PYTHONPATH=train .venv/bin/python train/scripts/eval.py "$@"

test: test-rust test-python

test-rust:
    cargo test --locked --workspace

test-python: sync
    .venv/bin/python -m pytest

export-onnx *args:
    PYTHONPATH=train uv run --with onnx python train/scripts/export_onnx.py "$@"

play *args:
    uv sync --locked --group play --inexact
    PYTHONPATH=train .venv/bin/python -m play.main "$@"

sync:
    uv sync --locked --group dev

# ── Utilities ──

# Clean build artifacts
clean:
    cargo clean
    rm -rf .venv
