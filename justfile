set positional-arguments
# Chinese Chess AlphaZero — Build & Run Recipes
# Usage: just <recipe>

# uv sync uses maturin to build the PyO3 extension.
train *args: sync
    .venv/bin/python src/main.py "$@"

tensorboard: sync
    .venv/bin/tensorboard --logdir local/runs

test: test-rust test-python

test-rust:
    cargo test --locked -p engine

test-python: sync
    .venv/bin/python -m pytest

build: sync
    cargo build --locked --release -p engine --examples

sync:
    uv sync --locked --group dev

# ── Utilities ──

# Clean build artifacts
clean:
    cargo clean
    rm -rf .venv
