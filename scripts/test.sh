#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Running Rust core unit & integration tests..."
cd "$ROOT_DIR/core"
cargo test

echo "==> Running offline --mock TextEdit demo..."
cargo run -- --mock

SWIFT_BIN="$(command -v swift || true)"
if [[ -z "$SWIFT_BIN" ]]; then
    echo "==> Swift is not installed; skipping native macOS build and XCTest tests."
    echo "Install Apple's Swift Command Line Tools to enable the native build."
else
    echo "==> Using Swift: $SWIFT_BIN"
    cd "$ROOT_DIR/native-macos"

    if "$SWIFT_BIN" -e 'import XCTest' >/dev/null 2>&1; then
        echo "==> XCTest is available; running Swift native unit tests..."
        "$SWIFT_BIN" test
        echo "==> Swift native unit tests passed."
    else
        echo "==> XCTest is unavailable in this Swift toolchain."
        echo "==> Skipping XCTest cases; compiling the native app and core targets instead..."
        "$SWIFT_BIN" build
        echo "==> Native app and core targets built successfully. XCTest cases were NOT run."
    fi
fi

echo "All available Phase 1 checks passed."
