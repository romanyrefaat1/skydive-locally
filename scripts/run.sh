
#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOCK_PATH="${MAC_AGENT_SOCKET:-/tmp/mac-agent-native.sock}"
ARG1="${1:-Open TextEdit and type Hello from Qwen3-8B}"
ARG2="${2:-}"
PROVIDER="${PROVIDER:-omlx}"

if [[ -n "${OMLX_API_KEY:-}" ]]; then
  export OMLX_API_KEY
else
  # Let the Rust client read ~/.omlx/settings.json or make an unauthenticated request.
  unset OMLX_API_KEY || true
fi
export ENABLE_THINKING="${ENABLE_THINKING:-0}"
export ENABLE_COMMAND_SPLITTING="${ENABLE_COMMAND_SPLITTING:-0}"
export VLM_OBSERVATION_MODE="${VLM_OBSERVATION_MODE:-full}"
export VLM_MAX_TOKENS="${VLM_MAX_TOKENS:-1536}"

# Model configuration
if [[ "$PROVIDER" == "omlx" ]]; then
  MODEL="${PLANNER_MODEL:-${MODEL:-qwen4}}"
else
  MODEL="${PLANNER_MODEL:-${MODEL:-qwen3:8b}}"
fi

# Tier 2 visual model
export VLM_MODEL="${VLM_MODEL:-qwen4}"

# Background writing model
export WRITING_MODEL="${WRITING_MODEL:-Qwen3-1.7B-MLX-4bit}"

# Other settings
export SPECULATIVE_LLM="${SPECULATIVE_LLM:-1}"

echo "==> Model configuration:"
echo "    Planner: $MODEL"
echo "    Tier 2: $VLM_MODEL"
echo "    Writer: $WRITING_MODEL"
echo "    Thinking: $([[ "$ENABLE_THINKING" == "1" || "$ENABLE_THINKING" == "true" ]] && echo ON || echo OFF) (ENABLE_THINKING)"
echo "    Command splitting: $([[ "$ENABLE_COMMAND_SPLITTING" == "1" || "$ENABLE_COMMAND_SPLITTING" == "true" ]] && echo ON || echo OFF) (ENABLE_COMMAND_SPLITTING)"
echo "    Vision observation: $VLM_OBSERVATION_MODE (VLM_OBSERVATION_MODE)"
echo "    VLM max tokens: $VLM_MAX_TOKENS (VLM_MAX_TOKENS)"

TRACE_FILE="$ROOT_DIR/trace.jsonl"
TIMING_FILE="${MAC_AGENT_TIMINGS:-$ROOT_DIR/timings.jsonl}"

if [[ "$TIMING_FILE" != /* ]]; then
  TIMING_FILE="$ROOT_DIR/$TIMING_FILE"
fi

export MAC_AGENT_TIMINGS="$TIMING_FILE"
OUTPUT_LOG="${MAC_AGENT_OUTPUT_LOG:-/tmp/mac-agent-output.log}"
if [[ "$OUTPUT_LOG" != /* ]]; then
  OUTPUT_LOG="$ROOT_DIR/$OUTPUT_LOG"
fi
export MAC_AGENT_OUTPUT_LOG="$OUTPUT_LOG"
: > "$OUTPUT_LOG"
REBUILD="${REBUILD:-0}"

NATIVE_PID=""
OLLAMA_PID=""

cleanup() {
  if [[ -n "$NATIVE_PID" ]] && kill -0 "$NATIVE_PID" 2>/dev/null; then
    kill "$NATIVE_PID" 2>/dev/null || true
    wait "$NATIVE_PID" 2>/dev/null || true
  fi

  if [[ -n "$OLLAMA_PID" ]] && kill -0 "$OLLAMA_PID" 2>/dev/null; then
    kill "$OLLAMA_PID" 2>/dev/null || true
  fi
}

trap cleanup EXIT

# 1. Ensure Ollama is running when using ollama provider
if [[ "$PROVIDER" == "ollama" ]]; then
  if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "==> Starting Ollama server..."
    ollama serve >/tmp/mac-agent-ollama.log 2>&1 &
    OLLAMA_PID=$!

    for _ in $(seq 1 30); do
      if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        break
      fi
      sleep 0.2
    done
  fi
fi

# 2. Build Swift native daemon only if binary is missing or sources changed
NATIVE_BIN="$ROOT_DIR/native-macos/.build/debug/MacAgentNative"
NEEDS_SWIFT_BUILD=0

if [[ "$REBUILD" == "1" || ! -x "$NATIVE_BIN" ]]; then
  NEEDS_SWIFT_BUILD=1
elif [[ -n "$(find "$ROOT_DIR/native-macos/Sources" "$ROOT_DIR/native-macos/Package.swift" -newer "$NATIVE_BIN" 2>/dev/null)" ]]; then
  NEEDS_SWIFT_BUILD=1
fi

if [[ "$NEEDS_SWIFT_BUILD" == "1" ]]; then
  echo "==> Building MacAgentNative..."
  (cd "$ROOT_DIR/native-macos" && swift build)
else
  echo "==> Using cached MacAgentNative binary (set REBUILD=1 to force rebuild)"
fi

echo "==> Starting MacAgentNative daemon..."

rm -f "$SOCK_PATH"

(
  cd "$ROOT_DIR/native-macos"
  exec env MAC_AGENT_SOCKET="$SOCK_PATH" MAC_AGENT_OUTPUT_LOG="$OUTPUT_LOG" .build/debug/MacAgentNative >/tmp/mac-agent-native.log 2>&1
) &

NATIVE_PID=$!

# Wait for Unix domain socket
for _ in $(seq 1 100); do
  if [[ -S "$SOCK_PATH" ]]; then
    break
  fi
  sleep 0.2
done

if [[ ! -S "$SOCK_PATH" ]]; then
  echo "Failed to start MacAgentNative. Log:" >&2
  cat /tmp/mac-agent-native.log >&2 || true
  exit 1
fi

# 3. Build Rust agent-core only if binary is missing or sources changed
BUILD_PROFILE="${BUILD_PROFILE:-release}"
RUST_BIN="$ROOT_DIR/core/target/$BUILD_PROFILE/agent-core"
NEEDS_RUST_BUILD=0

if [[ "$REBUILD" == "1" || ! -x "$RUST_BIN" ]]; then
  NEEDS_RUST_BUILD=1
elif [[ -n "$(find "$ROOT_DIR/core/src" "$ROOT_DIR/core/Cargo.toml" -newer "$RUST_BIN" 2>/dev/null)" ]]; then
  NEEDS_RUST_BUILD=1
fi

if [[ "$NEEDS_RUST_BUILD" == "1" ]]; then
  echo "==> Building agent-core..."

  if [[ "$BUILD_PROFILE" == "release" ]]; then
    (cd "$ROOT_DIR/core" && cargo build --release)
  else
    (cd "$ROOT_DIR/core" && cargo build)
  fi
fi

rm -f "$TRACE_FILE"

# 4. Run agent
if [[ "$ARG1" == "--activity" ]]; then
  echo "==> Running persistent Activity session ($PROVIDER: $MODEL)..."

  MAC_AGENT_SOCKET="$SOCK_PATH" "$RUST_BIN" \
    --provider "$PROVIDER" \
    --model "$MODEL" \
    --activity \
    --trace "$TRACE_FILE" 2>&1 | tee -a "$OUTPUT_LOG"

elif [[ "$ARG1" == "--interactive" ]]; then
  echo "==> Running persistent text session ($PROVIDER: $MODEL)..."

  MAC_AGENT_SOCKET="$SOCK_PATH" "$RUST_BIN" \
    --provider "$PROVIDER" \
    --model "$MODEL" \
    --interactive \
    --trace "$TRACE_FILE" 2>&1 | tee -a "$OUTPUT_LOG"

elif [[ "$ARG1" == "--voice" ]]; then
  echo "==> Running voice mode ($PROVIDER: $MODEL)..."

  MAC_AGENT_SOCKET="$SOCK_PATH" "$RUST_BIN" \
    --provider "$PROVIDER" \
    --model "$MODEL" \
    --voice \
    --trace "$TRACE_FILE" 2>&1 | tee -a "$OUTPUT_LOG"

elif [[ "$ARG1" == "--voice-file" ]]; then
  echo "==> Running voice-file mode ($PROVIDER: $MODEL): $ARG2"

  MAC_AGENT_SOCKET="$SOCK_PATH" "$RUST_BIN" \
    --provider "$PROVIDER" \
    --model "$MODEL" \
    --voice-file "$ARG2" \
    --trace "$TRACE_FILE" 2>&1 | tee -a "$OUTPUT_LOG"

else
  echo "==> Running task ($PROVIDER: $MODEL): $ARG1"

  MAC_AGENT_SOCKET="$SOCK_PATH" "$RUST_BIN" \
    --provider "$PROVIDER" \
    --model "$MODEL" \
    --task "$ARG1" \
    --trace "$TRACE_FILE" 2>&1 | tee -a "$OUTPUT_LOG"
fi

if [[ -f "$TRACE_FILE" ]]; then
  echo ""
  echo "==> Trace saved to $TRACE_FILE"
fi

echo "==> Timing log saved to $TIMING_FILE"
