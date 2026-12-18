# Local macOS AI Computer Agent — Phase 1 (Native Foundation)

Accessibility-first, local-only macOS computer-use foundation built for Apple Silicon (M1 Pro, 32GB).

## Architecture
- `core/` (Rust): `agent-core` — action schemas, `StateCache` + `UiDiff` delta computation, independent `PolicyEngine`, `InterruptController`, `UdsNativeBridge` (NDJSON over Unix Domain Socket), and `AgentExecutor` with deterministic postcondition verification.
- `native-macos/` (Swift): `MacAgentNative` — `AccessibilityObserver` (`AXUIElement` + `AXObserver`), `NativeActionExecutor` (`AXUIElement` + `NSWorkspace` + tagged `CGEvent`), `InputMonitor` (physical input pause + `Cmd+Shift+Esc` emergency stop), `ConfirmationOverlay`, `PermissionManager`, and `IPCServer`.

## Run on macOS (M1 Pro)
```bash
chmod +x scripts/build.sh scripts/test.sh
./scripts/test.sh
```

To run the live TextEdit demo on macOS:
```bash
# Terminal 1 (grant Accessibility permission when prompted):
cd native-macos && swift run MacAgentNative

# Terminal 2:
cd core && cargo run
```

For the floating activity panel, run a task with `./scripts/run.sh "your task"`. It shows the current model activity, the latest three agent output lines, and an in-panel answer field whenever the model asks for clarification.

## Voice mode

`scripts/run.sh --voice` enables read-only speculative planning by default; set `SPECULATIVE_LLM=0` to disable it. The command normalizer is warmed before voice listening begins, so optional language-model loading does not stall the first command. The planner starts on an eligible partial transcript, while at most one OCR/image prewarm is taken per utterance and only after speech reaches 6 seconds. Actions are never executed from partial events, and shorter utterances are observed normally after the final transcript. This is not a global screenshot limit; completed tasks and future tools can still request screenshots.

Planner turns propose one action at a time and re-observe before continuing. Canvas, icon-only, and weak-accessibility screens route directly to UI-TARS (`VLM_MODEL`, default `ui_tars_2b_mlx_4bit`), which returns one compact action per model call against a shortlist of up to 15 numbered targets. The fixed rules precede the changing task/target list, and UI-TARS calls log cached prompt-token counts reported by oMLX so prefix reuse can be verified. Opening an app or URL is allowed from the user's instruction without seeing the destination first; clicks and other target interactions still require grounded UI evidence. URLs are opened in the named browser (or the frontmost browser when one is active), and page-title changes are treated as asynchronous.

Supported one-step commands are handled by the deterministic/semantic fast paths before planner or screenshot work. For compound commands that are not already routable, an optional compact oMLX splitter classifies ordered steps as direct functions, AX/text planning, or visual grounding. Function routes execute immediately; remaining steps use the normal task planner, with screenshots requested only when the step needs visual grounding. Each step must verify before the next begins, and a failed step stops the sequence.

Native screenshot/OCR requests are serialized so at most one capture is active at a time; requests are not count-limited. Capture timing spans end with `success`, `error`, or `timeout`, and visual coordinate actions are mapped from screenshot pixels to screen points while retaining their grounding source in the action trace.

Timed-out OCR capture requests send a best-effort cancellation to the native daemon. Capture timing events include request IDs and stage outcomes for diagnosing capture stalls.

# skydive-locally
