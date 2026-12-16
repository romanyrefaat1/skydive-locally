#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Building Swift macOS native integration (arm64)..."
cd "$ROOT_DIR/native-macos"
swift build -c release

echo "==> Building Rust agent core..."
cd "$ROOT_DIR/core"
cargo build --release

echo "Build complete."
