import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit

public struct ScreenSettleResultDTO: Codable, Equatable {
    public let settled: Bool
    public let last_diff: Double
    public let quiet_for_ms: UInt64
    public let elapsed_ms: UInt64

    public init(settled: Bool, last_diff: Double, quiet_for_ms: UInt64, elapsed_ms: UInt64) {
        self.settled = settled
        self.last_diff = last_diff
        self.quiet_for_ms = quiet_for_ms
        self.elapsed_ms = elapsed_ms
    }
}

/// Lightweight ScreenCaptureKit frame-differing monitor with a higher-resolution luma grid.
/// Starts lazily on demand and auto-stops after 30s of inactivity to keep idle CPU at 0%.
@available(macOS 14.0, *)
public final class ScreenDiffMonitor: NSObject, SCStreamOutput, @unchecked Sendable {
    private let lock = NSLock()
    private let sampleQueue = DispatchQueue(label: "macagent.screen_diff.sample", qos: .utility)

    private var stream: SCStream?
    private var isStarting = false
    private var prevLuma: [UInt8]?
    private var lastChangeMs: UInt64 = 0
    private var lastQueryMs: UInt64 = 0
    private var lastDiffScore: Double = 0.0
    private var changeGeneration: UInt64 = 0
    private var idleTimer: DispatchSourceTimer?

    private let gridWidth = 320
    private let gridHeight = 180
    private let pixelDeltaThreshold: Int = 8
    // Keep settling conservative, but make action-change detection sensitive to small UI effects.
    private let diffFractionThreshold: Double = 0.015
    private let watchDiffFractionThreshold: Double = 0.00025
    private let idleTimeoutMs: UInt64 = 30_000

    public override init() {
        super.init()
    }

    public func waitForSettle(quietMs: UInt64, timeoutMs: UInt64) async -> ScreenSettleResultDTO {
        let startMs = Self.nowMs()
        touchQueryTimestamp(startMs)
        await ensureStarted()

        let effectiveQuiet = max(quietMs, 80)
        let effectiveTimeout = max(timeoutMs, effectiveQuiet)

        while true {
            let now = Self.nowMs()
            let (lastChange, lastDiff) = snapshotState()
            let quietFor = now >= lastChange ? (now - lastChange) : 0
            let elapsed = now >= startMs ? (now - startMs) : 0

            if quietFor >= effectiveQuiet && lastDiff <= diffFractionThreshold {
                return ScreenSettleResultDTO(
                    settled: true,
                    last_diff: lastDiff,
                    quiet_for_ms: quietFor,
                    elapsed_ms: elapsed
                )
            }
            if elapsed >= effectiveTimeout {
                return ScreenSettleResultDTO(
                    settled: false,
                    last_diff: lastDiff,
                    quiet_for_ms: quietFor,
                    elapsed_ms: elapsed
                )
            }
            try? await Task.sleep(nanoseconds: 50_000_000) // 50ms poll
        }
    }

    /// Starts monitoring before a pointer action and returns the current frame-change generation.
    public func screenChangeGeneration() async -> UInt64? {
        touchQueryTimestamp(Self.nowMs())
        await ensureStarted()
        lock.lock()
        defer { lock.unlock() }
        guard stream != nil else { return nil }
        return changeGeneration
    }

    /// Waits for a screen change that happened after the supplied generation.
    public func waitForChange(
        sinceGeneration: UInt64? = nil,
        timeoutMs: UInt64
    ) async -> Bool {
        let startMs = Self.nowMs()
        touchQueryTimestamp(startMs)
        let baseline: UInt64
        if let sinceGeneration {
            baseline = sinceGeneration
            await ensureStarted()
        } else {
            baseline = currentChangeGeneration()
            await ensureStarted()
        }

        while Self.nowMs() - startMs < max(timeoutMs, 100) {
            if hasScreenChanged(since: baseline) {
                touchQueryTimestamp(Self.nowMs())
                return true
            }
            try? await Task.sleep(nanoseconds: 80_000_000)
        }
        return false
    }

    private func currentChangeGeneration() -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return changeGeneration
    }

    private func hasScreenChanged(since baseline: UInt64) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return changeGeneration > baseline
    }

    private func touchQueryTimestamp(_ now: UInt64) {
        lock.lock()
        lastQueryMs = now
        lock.unlock()
    }

    private func snapshotState() -> (UInt64, Double) {
        lock.lock()
        let change = lastChangeMs
        let diff = lastDiffScore
        lock.unlock()
        return (change, diff)
    }

    private func ensureStarted() async {
        lock.lock()
        let alreadyRunning = (stream != nil || isStarting)
        if !alreadyRunning {
            isStarting = true
        }
        lock.unlock()

        if alreadyRunning { return }

        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let display = content.displays.first else {
                lock.lock()
                isStarting = false
                lock.unlock()
                return
            }

            let myPid = ProcessInfo.processInfo.processIdentifier
            let ownWindows = content.windows.filter { $0.owningApplication?.processID == myPid }
            let filter = SCContentFilter(display: display, excludingWindows: ownWindows)
            let config = SCStreamConfiguration()
            config.width = gridWidth
            config.height = gridHeight
            config.minimumFrameInterval = CMTime(value: 1, timescale: 8) // 8 FPS (125ms latency)
            config.pixelFormat = kCVPixelFormatType_32BGRA
            config.showsCursor = false
            config.queueDepth = 2

            let scStream = SCStream(filter: filter, configuration: config, delegate: nil)
            try scStream.addStreamOutput(self, type: .screen, sampleHandlerQueue: sampleQueue)
            try await scStream.startCapture()

            let now = Self.nowMs()
            lock.lock()
            self.stream = scStream
            self.isStarting = false
            self.lastChangeMs = now
            self.lastQueryMs = now
            lock.unlock()

            startIdleWatchdog()
        } catch {
            lock.lock()
            self.isStarting = false
            lock.unlock()
        }
    }

    private func startIdleWatchdog() {
        let timer = DispatchSource.makeTimerSource(queue: sampleQueue)
        timer.schedule(deadline: .now() + 10, repeating: 10)
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            let now = Self.nowMs()
            self.lock.lock()
            let idleFor = now >= self.lastQueryMs ? (now - self.lastQueryMs) : 0
            let shouldStop = idleFor >= self.idleTimeoutMs && self.stream != nil
            let activeStream = shouldStop ? self.stream : nil
            if shouldStop {
                self.stream = nil
                self.prevLuma = nil
            }
            self.lock.unlock()

            if let activeStream {
                self.idleTimer?.cancel()
                self.idleTimer = nil
                Task { try? await activeStream.stopCapture() }
            }
        }
        lock.lock()
        idleTimer?.cancel()
        idleTimer = timer
        lock.unlock()
        timer.resume()
    }

    public func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let count = width * height
        guard count > 0 else { return }

        let ptr = base.assumingMemoryBound(to: UInt8.self)
        var currentLuma = [UInt8](repeating: 0, count: count)
        for y in 0..<height {
            let row = ptr + y * bytesPerRow
            let outOffset = y * width
            for x in 0..<width {
                let px = x * 4
                let b = Int(row[px])
                let g = Int(row[px + 1])
                let r = Int(row[px + 2])
                // Fast integer Rec.601 luma approximation
                currentLuma[outOffset + x] = UInt8((r * 77 + g * 150 + b * 29) >> 8)
            }
        }

        let now = Self.nowMs()
        lock.lock()
        if let prev = prevLuma, prev.count == count {
            var changed = 0
            for i in 0..<count {
                if abs(Int(currentLuma[i]) - Int(prev[i])) > pixelDeltaThreshold {
                    changed += 1
                }
            }
            let diff = Double(changed) / Double(count)
            lastDiffScore = diff
            if diff > watchDiffFractionThreshold {
                changeGeneration &+= 1
            }
            if diff > diffFractionThreshold {
                lastChangeMs = now
            }
        } else {
            lastDiffScore = 0.0
            lastChangeMs = now
        }
        prevLuma = currentLuma
        lock.unlock()
    }

    private static func nowMs() -> UInt64 {
        UInt64(Date().timeIntervalSince1970 * 1000.0)
    }
}
