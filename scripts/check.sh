#!/usr/bin/env bash
set -euo pipefail

echo "==> Checking formatting (cargo fmt --all -- --check)"
cargo fmt --all -- --check

echo "==> Running clippy (cargo clippy --workspace --all-targets -- -D warnings)"
cargo clippy --workspace --all-targets -- -D warnings

echo "==> Running tests (cargo test --workspace)"
cargo test --workspace

echo "==> Quality gate PASSED"
