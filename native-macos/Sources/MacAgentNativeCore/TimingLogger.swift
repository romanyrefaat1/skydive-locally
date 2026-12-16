import Darwin
import Foundation

enum TimingLogger {
    private static let lock = NSLock()

    static func start(_ operation: String, details: [String: Any] = [:]) -> TimingMeasurement {
        TimingMeasurement(operation: operation, details: details)
    }

    fileprivate static func write(
        _ operation: String,
        spanID: String,
        phase: String,
        elapsedMs: Double?,
        details: [String: Any]
    ) {
        let timestamp = Int(Date().timeIntervalSince1970 * 1000)
        var entry: [String: Any] = [
            "timestamp_unix_ms": timestamp,
            "span_id": spanID,
            "task_id": NSNull(),
            "operation": operation,
            "phase": phase,
            "details": details
        ]
        if let elapsedMs {
            entry["elapsed_ms"] = elapsedMs
        } else {
            entry["elapsed_ms"] = NSNull()
        }
        guard let data = try? JSONSerialization.data(withJSONObject: entry),
              var line = String(data: data, encoding: .utf8) else {
            fputs("[Timing] Failed to serialize timing event '\(operation)'\n", stderr)
            return
        }
        line.append("\n")

        let path = ProcessInfo.processInfo.environment["MAC_AGENT_TIMINGS"] ?? "timings.jsonl"
        let url = URL(fileURLWithPath: path)
        lock.lock()
        defer { lock.unlock() }
        let descriptor = url.path.withCString {
            Darwin.open($0, O_WRONLY | O_CREAT | O_APPEND, S_IRUSR | S_IWUSR)
        }
        guard descriptor >= 0 else {
            fputs("[Timing] Failed to open \(path): \(String(cString: strerror(errno)))\n", stderr)
            return
        }

        let payloadData = Data(line.utf8)
        let written = payloadData.withUnsafeBytes { buffer -> Bool in
            guard let baseAddress = buffer.baseAddress else { return true }
            var offset = 0
            while offset < buffer.count {
                let count = Darwin.write(
                    descriptor,
                    baseAddress.advanced(by: offset),
                    buffer.count - offset
                )
                guard count > 0 else { return false }
                offset += count
            }
            return true
        }
        if !written {
            fputs("[Timing] Failed to write \(path): \(String(cString: strerror(errno)))\n", stderr)
        }
        if Darwin.close(descriptor) != 0 {
            fputs("[Timing] Failed to close \(path): \(String(cString: strerror(errno)))\n", stderr)
        }
    }

    final class TimingMeasurement: @unchecked Sendable {
        private let operation: String
        private let spanID = "swift-\(UUID().uuidString)"
        private let startedAt = DispatchTime.now().uptimeNanoseconds
        private let details: [String: Any]
        private let completionLock = NSLock()
        private var isFinished = false

        init(operation: String, details: [String: Any]) {
            self.operation = operation
            self.details = details
            TimingLogger.write(
                operation,
                spanID: spanID,
                phase: "start",
                elapsedMs: nil,
                details: details
            )
        }

        func finish(phase: String = "end", details additionalDetails: [String: Any] = [:]) {
            completionLock.lock()
            guard !isFinished else {
                completionLock.unlock()
                return
            }
            isFinished = true
            completionLock.unlock()
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - startedAt) / 1_000_000
            let finalDetails = details.merging(additionalDetails) { _, new in new }
            TimingLogger.write(
                operation,
                spanID: spanID,
                phase: phase,
                elapsedMs: elapsedMs,
                details: finalDetails
            )
        }

        deinit {
            finish()
        }
    }
}
