import Darwin
import Foundation

/// Lightweight NDJSON Unix Domain Socket server bridging Swift native APIs to the Rust agent core.
public final class IPCServer {
    private let socketPath: String
    private let observer: AccessibilityObserver
    private let executor: NativeActionExecutor
    private let appIndex: AppIndex
    private let voiceListener: VoiceListener?
    private let inputMonitor: InputMonitor?
    private let onAgentStatus: ((String) -> Void)?
    private let onUserInputRequest: ((String, @escaping (String?) -> Void) -> Void)?
    private let visionFallback = VisionFallback()
    private let screenDiffMonitor = ScreenDiffMonitor()
    private let captureGate = CaptureSerialGate()
    private let captureTaskLock = NSLock()
    private var captureTasks: [String: Task<Void, Never>] = [:]
    private var captureTimings: [String: TimingLogger.TimingMeasurement] = [:]
    private var listenFd: Int32 = -1
    private var acceptSource: DispatchSourceRead?
    private var clientFds: [Int32] = []
    private let clientLock = NSLock()
    private let writeLock = NSLock()
    private let queue = DispatchQueue(label: "com.macagent.ipc", qos: .userInteractive)
    private let workQueue = DispatchQueue(label: "com.macagent.ipc.work", qos: .userInteractive, attributes: .concurrent)

    public init(
        socketPath: String,
        observer: AccessibilityObserver,
        executor: NativeActionExecutor,
        appIndex: AppIndex,
        voiceListener: VoiceListener? = nil,
        inputMonitor: InputMonitor? = nil,
        onAgentStatus: ((String) -> Void)? = nil,
        onUserInputRequest: ((String, @escaping (String?) -> Void) -> Void)? = nil
    ) {
        self.socketPath = socketPath
        self.observer = observer
        self.executor = executor
        self.appIndex = appIndex
        self.voiceListener = voiceListener
        self.inputMonitor = inputMonitor
        self.onAgentStatus = onAgentStatus
        self.onUserInputRequest = onUserInputRequest
    }

    public func start() throws {
        unlink(socketPath)
        listenFd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard listenFd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let bytes = socketPath.utf8CString
        guard bytes.count <= MemoryLayout.size(ofValue: addr.sun_path) else {
            close(listenFd)
            throw NSError(domain: "IPCServer", code: 1, userInfo: [NSLocalizedDescriptionKey: "Socket path too long"])
        }
        withUnsafeMutablePointer(to: &addr.sun_path.0) { ptr in
            bytes.withUnsafeBufferPointer { buf in
                ptr.initialize(from: buf.baseAddress!, count: buf.count)
            }
        }

        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(listenFd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bindRes == 0 else {
            close(listenFd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        guard listen(listenFd, 8) == 0 else {
            close(listenFd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }

        let src = DispatchSource.makeReadSource(fileDescriptor: listenFd, queue: queue)
        src.setEventHandler { [weak self] in
            self?.acceptClient()
        }
        src.resume()
        acceptSource = src
    }

    private func acceptClient() {
        let fd = accept(listenFd, nil, nil)
        guard fd >= 0 else { return }
        clientLock.lock()
        clientFds.append(fd)
        clientLock.unlock()

        let readSrc = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
        var buffer = Data()
        readSrc.setEventHandler { [weak self] in
            guard let self else { return }
            var chunk = [UInt8](repeating: 0, count: 4096)
            let n = read(fd, &chunk, chunk.count)
            if n <= 0 {
                readSrc.cancel()
                self.removeClient(fd)
                close(fd)
                return
            }
            buffer.append(contentsOf: chunk[0..<n])
            while let newlineIdx = buffer.firstIndex(of: 0x0A) {
                let lineData = buffer.subdata(in: 0..<newlineIdx)
                buffer.removeSubrange(0...newlineIdx)
                self.handleLine(lineData, fd: fd)
            }
        }
        readSrc.resume()
    }

    private func removeClient(_ fd: Int32) {
        clientLock.lock()
        clientFds.removeAll { $0 == fd }
        clientLock.unlock()
    }

    public func broadcastEvent(_ payload: [String: Any]) {
        let envelope: [String: Any] = ["type": "event", "event": payload]
        guard let data = try? JSONSerialization.data(withJSONObject: envelope),
              var line = String(data: data, encoding: .utf8) else { return }
        line.append("\n")

        clientLock.lock()
        let fds = clientFds
        clientLock.unlock()

        let bytes = Array(line.utf8)
        for fd in fds {
            writeAll(fd: fd, bytes: bytes)
        }
    }

    private func writeAll(fd: Int32, bytes: [UInt8]) {
        writeLock.lock()
        defer { writeLock.unlock() }
        var offset = 0
        while offset < bytes.count {
            let written = bytes.withUnsafeBytes { rawBuf -> Int in
                guard let base = rawBuf.baseAddress else { return -1 }
                return Darwin.write(fd, base.advanced(by: offset), bytes.count - offset)
            }
            if written > 0 {
                offset += written
            } else if written < 0 && (errno == EINTR || errno == EAGAIN) {
                usleep(500)
                continue
            } else {
                break
            }
        }
    }

    private func handleLine(_ data: Data, fd: Int32) {
        guard let req = try? JSONDecoder().decode(IpcRequestDTO.self, from: data) else {
            sendResponse(fd: fd, id: "unknown", ok: false, payload: nil, error: "Invalid JSON request")
            return
        }

        switch req.type {
        case "ping":
            sendResponse(fd: fd, id: req.id, ok: true, payload: ["pong": true], error: nil)

        case "check_permissions":
            let perms = PermissionManager.status(promptIfNeeded: true)
            sendEncodableResponse(fd: fd, id: req.id, value: perms)

        case "list_apps":
            sendEncodableResponse(fd: fd, id: req.id, value: appIndex.list())

        case "list_menu_items":
            workQueue.async { [weak self] in
                guard let self else { return }
                self.sendEncodableResponse(fd: fd, id: req.id, value: self.observer.listMenuItems())
            }

        case "get_snapshot":
            let forceRefresh = req.force_refresh ?? false
            workQueue.async { [weak self] in
                guard let self else { return }
                let snap = self.observer.getSnapshot(forceRefresh: forceRefresh)
                self.sendEncodableResponse(fd: fd, id: req.id, value: snap)
            }

        case "execute_native_action":
            guard let action = req.action else {
                sendResponse(fd: fd, id: req.id, ok: false, payload: nil, error: "Missing action")
                return
            }
            workQueue.async { [weak self] in
                guard let self else { return }
                do {
                    let observed = try self.executor.execute(action)
                    var payload: [String: Any] = [:]
                    if let observed { payload["observed_value"] = observed }
                    self.sendResponse(fd: fd, id: req.id, ok: true, payload: payload, error: nil)
                } catch {
                    self.sendResponse(fd: fd, id: req.id, ok: false, payload: nil, error: error.localizedDescription)
                }
            }

        case "show_confirmation":
            let title = req.title ?? "Confirm Action"
            let detail = req.detail ?? ""
            let delayMs = req.delay_ms ?? 1500
            workQueue.async { [weak self] in
                guard let self else { return }
                self.inputMonitor?.setSuppressed(true)
                let approved = ConfirmationOverlay.prompt(
                    title: title,
                    detail: detail,
                    delayMs: delayMs
                )
                self.inputMonitor?.setSuppressed(false, graceSeconds: 0.35)
                self.sendResponse(fd: fd, id: req.id, ok: true, payload: ["approved": approved], error: nil)
            }

        case "set_agent_status":
            let status = req.status ?? ""
            onAgentStatus?(status)
            sendResponse(fd: fd, id: req.id, ok: true, payload: [:], error: nil)

        case "request_user_input":
            guard let question = req.question, !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                sendResponse(fd: fd, id: req.id, ok: false, payload: nil, error: "Missing question")
                return
            }
            guard let onUserInputRequest else {
                sendResponse(fd: fd, id: req.id, ok: false, payload: nil, error: "Text input UI is unavailable")
                return
            }
            onUserInputRequest(question) { answer in
                var payload: [String: Any] = ["cancelled": answer == nil]
                if let answer { payload["answer"] = answer }
                self.sendResponse(fd: fd, id: req.id, ok: true, payload: payload, error: nil)
            }

        case "start_voice":
            guard let voiceListener else {
                sendResponse(fd: fd, id: req.id, ok: false, payload: nil, error: "VoiceListener not configured")
                return
            }
            sendResponse(fd: fd, id: req.id, ok: true, payload: ["listening": true], error: nil)
            Task {
                do {
                    try await voiceListener.startListening()
                } catch {
                    self.broadcastEvent([
                        "kind": "voice_status",
                        "state": "error",
                        "detail": error.localizedDescription,
                    ])
                }
            }

        case "stop_voice":
            voiceListener?.stopListening()
            sendResponse(fd: fd, id: req.id, ok: true, payload: ["listening": false], error: nil)

        case "get_screen_change_generation":
            Task {
                let generation = await self.screenDiffMonitor.screenChangeGeneration()
                self.sendResponse(fd: fd, id: req.id, ok: true, payload: ["generation": generation], error: nil)
            }

        case "wait_for_screen_change":
            let timeoutMs = req.timeout_ms ?? 30_000
            Task {
                let changed = await self.screenDiffMonitor.waitForChange(
                    sinceGeneration: req.since_generation,
                    timeoutMs: timeoutMs
                )
                self.sendResponse(fd: fd, id: req.id, ok: true, payload: ["changed": changed], error: nil)
            }

        case "wait_for_screen_settle":
            let quietMs = req.quiet_ms ?? 220
            let timeoutMs = req.timeout_ms ?? 1200
            Task {
                let status = await self.screenDiffMonitor.waitForSettle(
                    quietMs: quietMs,
                    timeoutMs: timeoutMs
                )
                self.sendEncodableResponse(fd: fd, id: req.id, value: status)
            }

        case "capture_ocr":
            let includeImage = req.include_image ?? false
            startCapture(
                requestID: req.id,
                includeImage: includeImage,
                targetPID: req.target_pid,
                captureMode: req.capture_mode ?? "focused_app",
                targetWindowTitle: req.target_window_title,
                targetWindowBounds: req.target_window_bounds,
                cropRect: req.crop_rect,
                fd: fd
            )

        case "cancel_capture":
            guard let requestID = req.request_id else {
                sendResponse(fd: fd, id: req.id, ok: false, payload: nil, error: "Missing request_id")
                return
            }
            cancelCapture(requestID: requestID)

        case "transcribe_audio":
            guard let voiceListener else {
                sendResponse(fd: fd, id: req.id, ok: false, payload: nil, error: "VoiceListener not configured")
                return
            }
            guard let audioPath = req.audio_path, !audioPath.isEmpty else {
                sendResponse(fd: fd, id: req.id, ok: false, payload: nil, error: "Missing audio_path")
                return
            }
            Task {
                do {
                    let text = try await voiceListener.transcribeAudioFile(path: audioPath)
                    self.sendResponse(fd: fd, id: req.id, ok: true, payload: ["text": text], error: nil)
                } catch {
                    self.sendResponse(fd: fd, id: req.id, ok: false, payload: nil, error: error.localizedDescription)
                }
            }

        default:
            sendResponse(fd: fd, id: req.id, ok: false, payload: nil, error: "Unknown request type: \(req.type)")
        }
    }

    private func startCapture(
        requestID: String,
        includeImage: Bool,
        targetPID: Int32?,
        captureMode: String,
        targetWindowTitle: String?,
        targetWindowBounds: [Double]?,
        cropRect: [Double]?,
        fd: Int32
    ) {
        let timing = TimingLogger.start(
            "ipc.capture_ocr",
            details: ["request_id": requestID, "include_image": includeImage]
        )
        captureTaskLock.lock()
        captureTimings[requestID] = timing
        let task = Task { [weak self] in
            guard let self else { return }
            await self.captureGate.acquire()
            let permitTiming = TimingLogger.start(
                "vision.capture_permit",
                details: ["request_id": requestID, "active_count": 1]
            )
            defer {
                self.removeCaptureTask(requestID: requestID)
            }
            do {
                try Task.checkCancellation()
                let result = try await self.visionFallback.captureFrontmostWindow(
                    requestID: requestID,
                    includeImage: includeImage,
                    targetPID: targetPID,
                    captureMode: captureMode,
                    targetWindowTitle: targetWindowTitle,
                    targetWindowBounds: targetWindowBounds,
                    cropRect: cropRect
                )
                try Task.checkCancellation()
                permitTiming.finish(
                    phase: "success",
                    details: ["request_id": requestID, "active_count": 0]
                )
                timing.finish(phase: "success", details: ["request_id": requestID])
                await self.captureGate.release()
                self.sendEncodableResponse(fd: fd, id: requestID, value: result)
            } catch {
                let phase = Task.isCancelled ? "timeout" : "error"
                permitTiming.finish(
                    phase: phase,
                    details: ["request_id": requestID, "active_count": 0]
                )
                timing.finish(
                    phase: phase,
                    details: ["request_id": requestID, "error": error.localizedDescription]
                )
                await self.captureGate.release()
                self.sendResponse(
                    fd: fd,
                    id: requestID,
                    ok: false,
                    payload: nil,
                    error: error.localizedDescription
                )
            }
        }
        captureTasks[requestID] = task
        captureTaskLock.unlock()
    }

    private func removeCaptureTask(requestID: String) {
        captureTaskLock.lock()
        captureTasks.removeValue(forKey: requestID)
        captureTimings.removeValue(forKey: requestID)
        captureTaskLock.unlock()
    }

    private func cancelCapture(requestID: String) {
        let timing = TimingLogger.start("ipc.cancel_capture", details: ["request_id": requestID])
        captureTaskLock.lock()
        let task = captureTasks[requestID]
        let captureTiming = captureTimings[requestID]
        captureTaskLock.unlock()
        visionFallback.cancelCapture(requestID: requestID)
        captureTiming?.finish(phase: "timeout", details: ["request_id": requestID])
        task?.cancel()
        timing.finish(details: ["task_found": task != nil])
    }

    private func sendEncodableResponse<T: Encodable>(fd: Int32, id: String, value: T) {
        guard let encoded = try? JSONEncoder().encode(value),
              let obj = try? JSONSerialization.jsonObject(with: encoded) else {
            sendResponse(fd: fd, id: id, ok: false, payload: nil, error: "Failed to encode payload")
            return
        }
        sendResponse(fd: fd, id: id, ok: true, payload: obj, error: nil)
    }

    private func sendResponse(fd: Int32, id: String, ok: Bool, payload: Any?, error: String?) {
        var msg: [String: Any] = ["type": "response", "id": id, "ok": ok]
        if let payload { msg["payload"] = payload }
        if let error { msg["error"] = error }
        guard let data = try? JSONSerialization.data(withJSONObject: msg),
              var line = String(data: data, encoding: .utf8) else { return }
        line.append("\n")
        let bytes = Array(line.utf8)
        writeAll(fd: fd, bytes: bytes)
    }
}
