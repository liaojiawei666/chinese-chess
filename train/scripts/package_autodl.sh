#!/usr/bin/env bash
# Run from the repository. Stage on the same filesystem for hard links.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p local
stage=$(mktemp -d local/autodl.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
root="$stage/chinese-chess"
split=data/supervised
mkdir -p "$root/$split"
git ls-files -co --exclude-standard -z -- engine train assets |
while IFS= read -r -d '' file; do
    if [[ -f "$file" && ! -L "$file" ]]; then
        cp -l --parents "$file" "$root/"
    fi
done
cp --parents .cargo/config.toml .python-version Cargo.{toml,lock} rust-toolchain.toml pyproject.toml uv.lock justfile README.md "$root/"
cp -l "$split"/{train.bin,validation.bin,counts.json} "$root/$split/"
(
    cd "$root"
    sha256sum "$split"/{train.bin,validation.bin,counts.json} > SHA256SUMS
    ln -s /root/autodl-tmp/chess/local local
    ln -s ../local/runs data/runs
    ln -s ../local/evals data/evals
)
tar -C "$stage" -cf "$stage/chess.tar" chinese-chess
mv "$stage/chess.tar" local/chess-autodl.tar
