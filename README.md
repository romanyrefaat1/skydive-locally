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
# skydive-locally
