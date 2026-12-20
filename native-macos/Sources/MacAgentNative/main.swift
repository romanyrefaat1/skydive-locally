import AppKit
import Foundation
import MacAgentNativeCore

let socketPath = ProcessInfo.processInfo.environment["MAC_AGENT_SOCKET"] ?? "/tmp/mac-agent-native.sock"

let app = NSApplication.shared
app.setActivationPolicy(.accessory)

let appIndex = AppIndex()
let voiceListener = VoiceListener()
let observer = AccessibilityObserver()
let executor = NativeActionExecutor(observer: observer, appIndex: appIndex)
let inputMonitor = InputMonitor()
let outputLogPath = ProcessInfo.processInfo.environment["MAC_AGENT_OUTPUT_LOG"] ?? "/tmp/mac-agent-output.log"
let monitor = AgentMonitorController(logPath: outputLogPath)
monitor.show()
let server = IPCServer(
    socketPath: socketPath,
    observer: observer,
    executor: executor,
    appIndex: appIndex,
    voiceListener: voiceListener,
    inputMonitor: inputMonitor,
    onAgentStatus: { monitor.updateStatus($0) },
    onUserInputRequest: { question, completion in
        monitor.requestInput(for: question, completion: completion)
    }
)

monitor.onSubmitTask = { [weak server] text in
    server?.broadcastEvent([
        "kind": "task_submitted",
        "text": text,
    ])
}

monitor.onModeChange = { mode in
    switch mode {
    case .voice:
        Task {
            do {
                try await voiceListener.startListening()
            } catch {
                monitor.updateStatus("error|Voice start failed: \(error.localizedDescription)")
            }
        }
    case .text:
        voiceListener.stopListening()
    }
}

observer.onSnapshotChanged = { snap in
    guard let data = try? JSONEncoder().encode(snap),
          let obj = try? JSONSerialization.jsonObject(with: data) else { return }
    server.broadcastEvent([
        "kind": "accessibility_changed",
        "snapshot": obj,
    ])
}

inputMonitor.onUserInput = { kind in
    let nowMs = UInt64(Date().timeIntervalSince1970 * 1000)
    server.broadcastEvent([
        "kind": "user_input_detected",
        "input_kind": kind,
        "timestamp_ms": nowMs,
    ])
}

inputMonitor.onEmergencyStop = {
    let nowMs = UInt64(Date().timeIntervalSince1970 * 1000)
    server.broadcastEvent([
        "kind": "emergency_stop_pressed",
        "timestamp_ms": nowMs,
    ])
}


voiceListener.onPartialTranscript = { text, durationMs in
    server.broadcastEvent([
        "kind": "voice_partial",
        "text": text,
        "duration_ms": durationMs,
    ])
}

voiceListener.onFinalTranscript = { text, durationMs in
    server.broadcastEvent([
        "kind": "voice_final",
        "text": text,
        "duration_ms": durationMs,
    ])
}

voiceListener.onStatus = { state, detail in
    monitor.updateStatus("working|\(detail ?? state)")
    var payload: [String: Any] = [
        "kind": "voice_status",
        "state": state,
    ]
    if let detail { payload["detail"] = detail }
    server.broadcastEvent(payload)
}

do {
    try server.start()
    inputMonitor.start()
    print("[MacAgentNative] Listening on \(socketPath) (Cmd+Shift+Esc for emergency stop)")
    app.run()
} catch {
    fputs("[MacAgentNative] Failed to start: \(error)\n", stderr)
    exit(1)
}
