#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 \"task instruction\""
  echo
  echo "Example:"
  echo "$0 \"Extend the API diagram with HTTP methods, JSON, status codes, and a Python requests example.\""
  exit 2
fi

TASK="$*"
STAMP="$(date +%Y%m%d-%H%M%S)"
RUN_NAME="ab-test-vision-observation-$STAMP"
RESULTS_DIR="$ROOT_DIR/$RUN_NAME"
REPORT="$ROOT_DIR/$RUN_NAME.md"
mkdir -p "$RESULTS_DIR"

BRANCH="$(git branch --show-current 2>/dev/null || echo unknown)"
COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
PLANNER_MODEL="${PLANNER_MODEL:-${MODEL:-qwen4}}"
VLM_MODEL="${VLM_MODEL:-qwen4}"
PROVIDER="${PROVIDER:-omlx}"

write_report() {
  cat > "$REPORT" <<EOF
# Vision observation A/B test — $STAMP

- Branch: $BRANCH
- Commit: $COMMIT
- Provider: $PROVIDER
- Planner model: $PLANNER_MODEL
- Vision model: $VLM_MODEL
- Command splitting: disabled for both trials
- Task: $TASK

## Trial A — screenshot only

- Mode: `VLM_OBSERVATION_MODE=screenshot_only`
- AX tree sent to vision model: no
- OCR targets sent to vision model: no
- Process exit code: ${A_STATUS:-not run}
- Last outcome line: ${A_SUMMARY:-not run}
- Full log: `$RUN_NAME/A-screenshot-only.log`
- Native output: `$RUN_NAME/A-screenshot-only-native-output.log`
- Trace: `$RUN_NAME/A-screenshot-only-trace.jsonl`
- Timings: `$RUN_NAME/A-screenshot-only-timings.jsonl`

## Trial B — screenshot + OCR + AX

- Mode: `VLM_OBSERVATION_MODE=full`
- AX tree sent to vision model: yes
- OCR targets sent to vision model: yes
- Process exit code: ${B_STATUS:-not run}
- Last outcome line: ${B_SUMMARY:-not run}
- Full log: `$RUN_NAME/B-screenshot-ocr-ax.log`
- Native output: `$RUN_NAME/B-screenshot-ocr-ax-native-output.log`
- Trace: `$RUN_NAME/B-screenshot-ocr-ax-trace.jsonl`
- Timings: `$RUN_NAME/B-screenshot-ocr-ax-timings.jsonl`

## Interpretation

Compare visible deliverables, verified content-changing actions, visual checkpoints, action count, planner/VLM latency, retries, and false completion. Inspect the actual UI result; do not rely only on the model's completion summary.

**Baseline control:** Trial B is comparable only if the application is restored to the exact same starting state after Trial A (same scene, app/window, zoom, and visible panels).
EOF
}

run_trial() {
  local label="$1"
  local mode="$2"
  local log="$RESULTS_DIR/$label.log"
  local native_log="$RESULTS_DIR/$label-native-output.log"
  local timing_file="$RESULTS_DIR/$label-timings.jsonl"
  local trace_file="$RESULTS_DIR/$label-trace.jsonl"
  local status=0
  local summary=""

  echo
  echo "============================================================"
  echo "Running $label with VLM_OBSERVATION_MODE=$mode"
  echo "============================================================"

  set +e
  VLM_OBSERVATION_MODE="$mode" \
  ENABLE_COMMAND_SPLITTING=0 \
  MAC_AGENT_OUTPUT_LOG="$native_log" \
  MAC_AGENT_TIMINGS="$timing_file" \
    ./scripts/run.sh "$TASK" </dev/null 2>&1 | tee "$log"
  status=${PIPESTATUS[0]}
  set -e

  if [[ -f "$ROOT_DIR/trace.jsonl" ]]; then
    cp "$ROOT_DIR/trace.jsonl" "$trace_file"
  fi

  summary="$(grep -E 'Voice.*Outcome:|completed=(true|false)|SkydiveScript.*ran ' "$log" | tail -n 1 || true)"

  if [[ "$label" == "A-screenshot-only" ]]; then
    A_STATUS="$status"
    A_SUMMARY="${summary:-No structured outcome line found; inspect the log.}"
  else
    B_STATUS="$status"
    B_SUMMARY="${summary:-No structured outcome line found; inspect the log.}"
  fi

  write_report
  echo
  echo "Saved $label log: $log"
  echo "Saved $label timings: $timing_file"
  [[ -f "$trace_file" ]] && echo "Saved $label trace: $trace_file"
  return 0
}

write_report
echo "A/B report: $REPORT"
echo "Artifacts:  $RESULTS_DIR/"

run_trial "A-screenshot-only" "screenshot_only"

echo
echo "Trial A finished."
echo "Restore the EXACT starting UI state before Trial B."
echo "Undo Trial A's changes or reload the saved baseline. Keep the same app/window size, zoom, and visible panels."
read -r -p "When the original baseline is restored, press Enter to run Trial B..." _

run_trial "B-screenshot-ocr-ax" "full"

write_report
echo
echo "A/B test finished."
echo "Report: $REPORT"
echo "Artifacts: $RESULTS_DIR/"
