#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Running Rust core unit & integration tests..."
cd "$ROOT_DIR/core"
cargo test

echo "==> Running offline --mock TextEdit demo..."
cargo run -- --mock

echo "==> Running Swift native unit tests..."
cd "$ROOT_DIR/native-macos"
swift test

echo "All Phase 1 tests passed."
