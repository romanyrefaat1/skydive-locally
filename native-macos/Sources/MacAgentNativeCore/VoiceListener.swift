import AVFoundation
import FluidAudio
import Foundation

/// Phase 3 local voice pipeline:
/// Microphone (AVAudioEngine) -> 16 kHz mono Float32 -> Silero VAD (CoreML via FluidAudio)
/// -> Parakeet TDT 0.6B v3 (CoreML via FluidAudio) emitting partial and final transcripts.
public final class VoiceListener {
    public var onPartialTranscript: ((String, UInt64) -> Void)?
    public var onFinalTranscript: ((String, UInt64) -> Void)?
    public var onStatus: ((String, String?) -> Void)?

    private let stateQueue = DispatchQueue(label: "com.macagent.voice.state")
    private let audioEngine = AVAudioEngine()
    private var isListening = false
    private var isInitialized = false

    private var vadManager: VadManager?
    private var vadState: VadStreamState?
    private var asrManager: AsrManager?

    private var pendingSamples: [Float] = []
    private var speechBuffer: [Float] = []
    private var inSpeech = false
    private var silenceChunks = 0
    private var speechStartStreak = 0
    private var preSpeechChunk: [Float] = []
    private var chunksSincePartial = 0
    private var partialTaskInFlight = false
    private var lastPartialText = ""
    private var chunkContinuation: AsyncStream<[Float]>.Continuation?
    private var vadWorkerTask: Task<Void, Never>?

    private let chunkSize = 4096 // 256 ms at 16 kHz
    private let sampleRate: Double = 16000.0
    private let speechThreshold: Float = 0.62
    private let minSilenceChunks = 4 // ~1024 ms trailing silence balances responsiveness and mid-sentence pauses
    private let maxSpeechSamples = 16000 * 15 // 15 s cap per utterance
    private let partialIntervalChunks = 3 // emit partial every ~768 ms while speaking

    public init() {}

    public func ensureModelsLoaded() async throws {
        if isInitialized, vadManager != nil, asrManager != nil {
            return
        }
        let timing = TimingLogger.start(
            "voice.load_models",
            details: ["models": ["Silero VAD", "Parakeet TDT 0.6B v3"]]
        )
        defer { timing.finish() }
        onStatus?("loading_models", "Initializing Silero VAD and Parakeet TDT 0.6B v3 (CoreML)...")
        let vad = try await VadManager()
        let vState = await vad.makeStreamState()
        let models = try await AsrModels.downloadAndLoad(version: .v3)
        let asr = AsrManager(config: .default)
        try await asr.loadModels(models)

        self.vadManager = vad
        self.vadState = vState
        self.asrManager = asr
        self.isInitialized = true
        onStatus?("models_ready", "Silero VAD + Parakeet TDT 0.6B v3 ready")
    }

    public func startListening() async throws {
        if isListening { return }
        let granted = await requestMicrophonePermission()
        guard granted else {
            onStatus?("permission_denied", "Microphone permission not granted")
            throw NSError(
                domain: "VoiceListener",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Microphone permission not granted"]
            )
        }

        try await ensureModelsLoaded()

        let inputNode = audioEngine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        ) else {
            throw NSError(domain: "VoiceListener", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to create 16kHz mono format"])
        }
        guard let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
            throw NSError(domain: "VoiceListener", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to create AVAudioConverter"])
        }

        resetUtteranceState()
        isListening = true

        let (stream, continuation) = AsyncStream<[Float]>.makeStream(bufferingPolicy: .unbounded)
        stateQueue.sync {
            chunkContinuation = continuation
        }
        vadWorkerTask?.cancel()
        vadWorkerTask = Task { [weak self] in
            guard let self else { return }
            for await chunk in stream {
                if Task.isCancelled { break }
                await self.processVadChunk(chunk)
            }
        }

        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 4096, format: inputFormat) { [weak self] buffer, _ in
            guard let self, self.isListening else { return }
            let ratio = self.sampleRate / inputFormat.sampleRate
            let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 32
            guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: capacity) else { return }

            var error: NSError?
            var consumed = false
            converter.convert(to: outBuf, error: &error) { _, outStatus in
                if consumed {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                consumed = true
                outStatus.pointee = .haveData
                return buffer
            }
            guard error == nil, outBuf.frameLength > 0, let channelData = outBuf.floatChannelData?[0] else { return }
            let samples = Array(UnsafeBufferPointer(start: channelData, count: Int(outBuf.frameLength)))
            self.enqueueSamples(samples)
        }

        print("[VoiceListener] Starting AVAudioEngine (input sampleRate=\(inputFormat.sampleRate))...")
        audioEngine.prepare()
        try audioEngine.start()
        print("[VoiceListener] AVAudioEngine started.")
        onStatus?("listening", "Listening for speech (Silero VAD)")
    }

    public func stopListening() {
        if !isListening { return }
        isListening = false
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        stateQueue.sync {
            chunkContinuation?.finish()
            chunkContinuation = nil
        }
        vadWorkerTask?.cancel()
        vadWorkerTask = nil
        resetUtteranceState()
        onStatus?("stopped", "Microphone stopped")
    }

    public func transcribeAudioFile(path: String) async throws -> String {
        try await ensureModelsLoaded()
        guard let asr = asrManager else {
            throw NSError(domain: "VoiceListener", code: 4, userInfo: [NSLocalizedDescriptionKey: "ASR manager not initialized"])
        }
        let samples = try loadAudioFile16kMono(path: path)
        guard !samples.isEmpty else { return "" }
        let timing = TimingLogger.start(
            "voice.transcribe_audio_file",
            details: ["model": "Parakeet TDT 0.6B v3", "sample_count": samples.count]
        )
        defer { timing.finish() }
        var decoderState = TdtDecoderState.make(decoderLayers: await asr.decoderLayerCount)
        let res = try await asr.transcribe(samples, decoderState: &decoderState)
        return res.text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func requestMicrophonePermission() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            return true
        case .notDetermined:
            return await withCheckedContinuation { cont in
                AVCaptureDevice.requestAccess(for: .audio) { granted in
                    cont.resume(returning: granted)
                }
            }
        default:
            return false
        }
    }

    private func resetUtteranceState() {
        stateQueue.sync {
            pendingSamples.removeAll()
            speechBuffer.removeAll()
            inSpeech = false
            silenceChunks = 0
            speechStartStreak = 0
            preSpeechChunk.removeAll()
            chunksSincePartial = 0
            lastPartialText = ""
        }
    }

    private func enqueueSamples(_ samples: [Float]) {
        var continuation: AsyncStream<[Float]>.Continuation?
        var chunksToProcess: [[Float]] = []
        stateQueue.sync {
            pendingSamples.append(contentsOf: samples)
            while pendingSamples.count >= chunkSize {
                let chunk = Array(pendingSamples.prefix(chunkSize))
                pendingSamples.removeFirst(chunkSize)
                chunksToProcess.append(chunk)
            }
            continuation = chunkContinuation
        }
        for chunk in chunksToProcess {
            continuation?.yield(chunk)
        }
    }

    private func processVadChunk(_ chunk: [Float]) async {
        guard isListening, let vad = vadManager, let state = vadState else { return }
        let timing = TimingLogger.start(
            "voice.vad_chunk",
            details: ["sample_count": chunk.count]
        )
        defer { timing.finish() }
        do {
            let result = try await vad.processStreamingChunk(
                chunk,
                state: state,
                config: .default,
                returnSeconds: true,
                timeResolution: 2
            )
            vadState = result.state
            let isSpeech = result.probability >= speechThreshold

            if isSpeech {
                if !inSpeech {
                    speechStartStreak += 1
                    if speechStartStreak < 2 {
                        preSpeechChunk = chunk
                        return
                    }
                    inSpeech = true
                    silenceChunks = 0
                    chunksSincePartial = 0
                    lastPartialText = ""
                    if !preSpeechChunk.isEmpty {
                        speechBuffer.append(contentsOf: preSpeechChunk)
                        preSpeechChunk.removeAll()
                    }
                    onStatus?("speech_started", nil)
                }
                silenceChunks = 0
                speechBuffer.append(contentsOf: chunk)
                chunksSincePartial += 1

                if speechBuffer.count >= maxSpeechSamples {
                    await finalizeUtterance()
                } else if chunksSincePartial >= partialIntervalChunks,
                          speechBuffer.count >= 8000 {
                    let busy = stateQueue.sync { partialTaskInFlight }
                    if !busy {
                        chunksSincePartial = 0
                        schedulePartialTranscription(snapshot: speechBuffer)
                    }
                }
            } else if inSpeech {
                speechBuffer.append(contentsOf: chunk)
                silenceChunks += 1
                if silenceChunks >= minSilenceChunks {
                    await finalizeUtterance()
                }
            } else {
                speechStartStreak = 0
                preSpeechChunk.removeAll()
            }
        } catch {
            onStatus?("vad_error", error.localizedDescription)
        }
    }

    private func schedulePartialTranscription(snapshot: [Float]) {
        guard let asr = asrManager else { return }
        let alreadyBusy = stateQueue.sync { () -> Bool in
            if partialTaskInFlight { return true }
            partialTaskInFlight = true
            return false
        }
        if alreadyBusy { return }
        let durationMs = UInt64((Double(snapshot.count) / sampleRate) * 1000.0)
        Task { [weak self] in
            guard let self else { return }
            defer {
                self.stateQueue.sync { self.partialTaskInFlight = false }
            }
            let timing = TimingLogger.start(
                "voice.asr_partial",
                details: ["sample_count": snapshot.count, "audio_duration_ms": durationMs]
            )
            defer { timing.finish() }
            do {
                var decoderState = TdtDecoderState.make(decoderLayers: await asr.decoderLayerCount)
                let res = try await asr.transcribe(snapshot, decoderState: &decoderState)
                let text = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
                let shouldEmit = self.stateQueue.sync { () -> Bool in
                    guard self.isListening, !text.isEmpty, text != self.lastPartialText else {
                        return false
                    }
                    self.lastPartialText = text
                    return true
                }
                if shouldEmit {
                    self.onPartialTranscript?(text, durationMs)
                }
            } catch {
                // Ignore transient partial transcription errors
            }
        }
    }

    private func finalizeUtterance() async {
        let utterance = speechBuffer
        speechBuffer.removeAll()
        inSpeech = false
        silenceChunks = 0
        chunksSincePartial = 0
        stateQueue.sync { lastPartialText = "" }

        guard utterance.count >= 4000, let asr = asrManager else { return }
        let durationMs = UInt64((Double(utterance.count) / sampleRate) * 1000.0)
        let timing = TimingLogger.start(
            "voice.asr_final",
            details: ["sample_count": utterance.count, "audio_duration_ms": durationMs]
        )
        defer { timing.finish() }
        do {
            var decoderState = TdtDecoderState.make(decoderLayers: await asr.decoderLayerCount)
            let res = try await asr.transcribe(utterance, decoderState: &decoderState)
            let text = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !text.isEmpty {
                onFinalTranscript?(text, durationMs)
            }
        } catch {
            onStatus?("asr_error", error.localizedDescription)
        }
    }

    private func loadAudioFile16kMono(path: String) throws -> [Float] {
        let url = URL(fileURLWithPath: path)
        let file = try AVAudioFile(forReading: url)
        let inFormat = file.processingFormat
        let frameCount = AVAudioFrameCount(file.length)
        guard let inBuf = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: frameCount) else {
            return []
        }
        try file.read(into: inBuf)

        if inFormat.sampleRate == sampleRate && inFormat.channelCount == 1,
           let ch = inBuf.floatChannelData?[0] {
            return Array(UnsafeBufferPointer(start: ch, count: Int(inBuf.frameLength)))
        }

        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        ), let converter = AVAudioConverter(from: inFormat, to: targetFormat) else {
            throw NSError(domain: "VoiceListener", code: 5, userInfo: [NSLocalizedDescriptionKey: "Cannot resample audio file"])
        }

        let ratio = sampleRate / inFormat.sampleRate
        let outCapacity = AVAudioFrameCount(Double(inBuf.frameLength) * ratio) + 64
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCapacity) else {
            return []
        }

        var error: NSError?
        var consumed = false
        converter.convert(to: outBuf, error: &error) { _, outStatus in
            if consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return inBuf
        }
        if let error { throw error }
        guard let ch = outBuf.floatChannelData?[0] else { return [] }
        return Array(UnsafeBufferPointer(start: ch, count: Int(outBuf.frameLength)))
    }
}
