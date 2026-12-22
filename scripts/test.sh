#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# XCTest is shipped with the full Xcode macOS platform, not every standalone
# Command Line Tools / Swift installation. Resolve a matching Xcode toolchain
# before spending time running the Rust suite.
find_xcode_developer_dir() {
    local candidate=""
    local active=""

    if [[ -n "${DEVELOPER_DIR:-}" ]]; then
        active="$DEVELOPER_DIR"
    else
        active="$(xcode-select -p 2>/dev/null || true)"
    fi

    if [[ -n "$active" ]] \
        && [[ -x "$active/Toolchains/XcodeDefault.xctoolchain/usr/bin/swift" ]] \
        && [[ -d "$active/Platforms/MacOSX.platform/Developer/Library/Frameworks/XCTest.framework" ]]; then
        printf '%s\\n' "$active"
        return 0
    fi

    shopt -s nullglob
    local candidates=(
        /Applications/Xcode*.app/Contents/Developer
        "$HOME"/Applications/Xcode*.app/Contents/Developer
    )
    shopt -u nullglob

    for candidate in "${candidates[@]}"; do
        if [[ -x "$candidate/Toolchains/XcodeDefault.xctoolchain/usr/bin/swift" ]] \
            && [[ -d "$candidate/Platforms/MacOSX.platform/Developer/Library/Frameworks/XCTest.framework" ]]; then
            printf '%s\\n' "$candidate"
            return 0
        fi
    done

    return 1
}

XCODE_DEVELOPER_DIR="$(find_xcode_developer_dir || true)"
if [[ -z "$XCODE_DEVELOPER_DIR" ]]; then
    ACTIVE_DEVELOPER_DIR="$(xcode-select -p 2>/dev/null || echo 'not selected')"
    echo "error: Swift native tests require XCTest.framework from the full Xcode installation."
    echo "Active developer directory: $ACTIVE_DEVELOPER_DIR"
    echo "Install/open Xcode, then run:"
    echo "  sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer"
    echo "Or, without changing the system-wide selection, run:"
    echo "  DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer ./scripts/test.sh"
    exit 1
fi

SWIFT_BIN="$XCODE_DEVELOPER_DIR/Toolchains/XcodeDefault.xctoolchain/usr/bin/swift"
echo "==> Using Xcode Swift toolchain: $SWIFT_BIN"

echo "==> Running Rust core unit & integration tests..."
cd "$ROOT_DIR/core"
cargo test

echo "==> Running offline --mock TextEdit demo..."
cargo run -- --mock

echo "==> Running Swift native unit tests..."
cd "$ROOT_DIR/native-macos"
DEVELOPER_DIR="$XCODE_DEVELOPER_DIR" "$SWIFT_BIN" test

echo "All Phase 1 tests passed."
