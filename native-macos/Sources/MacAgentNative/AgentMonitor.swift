import AppKit
import SwiftUI

enum InputMode: String, CaseIterable {
    case text = "Text"
    case voice = "Voice"
}

final class AgentMonitorModel: ObservableObject {
    @Published var state = "idle"
    @Published var activity = "Waiting for a task"
    @Published var inputMode: InputMode = .text
    @Published var messageHeading: String?
    @Published var message = ""
    @Published var question: String?
    @Published var answer = ""
    @Published var logLines: [String] = []
    @Published var input = ""
    @Published var taskInput = ""
    var submitInput: ((String?) -> Void)?
    var submitTask: ((String) -> Void)?
    var onModeChange: ((InputMode) -> Void)?

    func setMode(_ mode: InputMode) {
        guard inputMode != mode else { return }
        inputMode = mode
        if mode == .voice && (state == "idle" || state == "ready") {
            activity = "Listening for voice..."
        } else if mode == .text && activity == "Listening for voice..." {
            activity = "Ready for a task"
        }
        onModeChange?(mode)
    }

    func updateStatus(_ rawStatus: String) {
        let parts = rawStatus.split(separator: "|", maxSplits: 1).map(String.init)
        guard parts.count == 2 else {
            state = "working"
            activity = rawStatus
            return
        }

        state = parts[0]
        activity = parts[1]
        if state == "reply" {
            messageHeading = "Model reply"
            message = activity
            question = nil
        } else if state == "question" {
            messageHeading = "Model question"
            message = activity
            question = activity
            input = ""
        }
    }

    func showQuestion(_ value: String, completion: @escaping (String?) -> Void) {
        state = "question"
        activity = "Waiting for your answer"
        messageHeading = "The model is asking"
        message = value
        question = value
        input = ""
        submitInput = completion
    }

    func sendAnswer() {
        let value = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !value.isEmpty else { return }
        submitInput?(value)
        submitInput = nil
        question = nil
        state = "working"
        activity = "Continuing with your answer"
        messageHeading = "Your answer"
        message = value
        input = ""
    }

    func sendTask() {
        let value = taskInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !value.isEmpty, state != "working", state != "question" else { return }
        submitTask?(value)
        taskInput = ""
        state = "working"
        activity = "Starting your task"
    }

    func cancelQuestion() {
        submitInput?(nil)
        submitInput = nil
        question = nil
        state = "ready"
        activity = "Question cancelled"
        messageHeading = "Question cancelled"
    }
}

private struct AgentMonitorView: View {
    @ObservedObject var model: AgentMonitorModel

    private var stateColor: Color {
        if model.inputMode == .voice && (model.state == "idle" || model.state == "ready") {
            return .purple
        }
        return switch model.state {
        case "question": .orange
        case "reply", "ready": .green
        case "watching": .orange
        case "error": .red
        default: .blue
        }
    }

    private var isBusy: Bool {
        model.state == "working" || model.state == "question"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Header + live Voice/Text toggle
            HStack(alignment: .center, spacing: 10) {
                ZStack {
                    Circle()
                        .fill(stateColor.opacity(0.2))
                        .frame(width: 24, height: 24)
                    Circle()
                        .fill(stateColor)
                        .frame(width: 10, height: 10)
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text(model.state.capitalized)
                        .font(.subheadline.weight(.semibold))
                    Text(model.activity)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
                Spacer(minLength: 4)
                Picker("", selection: Binding(
                    get: { model.inputMode },
                    set: { model.setMode($0) }
                )) {
                    Label("Text", systemImage: "keyboard").tag(InputMode.text)
                    Label("Voice", systemImage: "mic.fill").tag(InputMode.voice)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 132)
            }
            .padding(10)
            .background(.regularMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(.primary.opacity(0.08), lineWidth: 1)
            )

            // Question or Reply card
            if let heading = model.messageHeading, !model.message.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    Text(heading.uppercased())
                        .font(.caption2.weight(.bold))
                        .tracking(0.6)
                        .foregroundStyle(model.state == "question" ? .orange : .blue)
                    Text(model.message)
                        .font(.callout.weight(.medium))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)

                    if model.question != nil {
                        TextField("Type your answer...", text: $model.input, axis: .vertical)
                            .lineLimit(1...4)
                            .textFieldStyle(.roundedBorder)
                            .onSubmit(model.sendAnswer)
                        HStack {
                            Button("Cancel") { model.cancelQuestion() }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .keyboardShortcut(.cancelAction)
                            Spacer()
                            Button("Send Answer") { model.sendAnswer() }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.small)
                                .keyboardShortcut(.defaultAction)
                                .disabled(model.input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                    }
                }
                .padding(12)
                .background((model.state == "question" ? Color.orange : Color.blue).opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder((model.state == "question" ? Color.orange : Color.blue).opacity(0.28), lineWidth: 1)
                )
            }

            // Recent output card
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("ACTIVITY")
                        .font(.caption2.weight(.bold))
                        .tracking(0.6)
                        .foregroundStyle(.secondary)
                    Spacer()
                    if !model.logLines.isEmpty {
                        Button("Clear") { model.logLines.removeAll() }
                            .buttonStyle(.plain)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        if model.logLines.isEmpty {
                            Text("Agent steps and output will appear here.")
                                .font(.caption)
                                .foregroundStyle(.tertiary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.vertical, 6)
                        } else {
                            ForEach(Array(model.logLines.enumerated()), id: \.offset) { item in
                                Text(item.element)
                                    .font(.system(.caption2, design: .monospaced))
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .padding(.vertical, 2)
                            }
                        }
                    }
                }
                .frame(maxHeight: .infinity)
            }
            .padding(10)
            .background(.regularMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(.primary.opacity(0.08), lineWidth: 1)
            )

            // Bottom composer (always usable in Text mode; shows mic indicator in Voice mode)
            VStack(alignment: .leading, spacing: 6) {
                if model.inputMode == .voice {
                    HStack(spacing: 6) {
                        Image(systemName: "waveform")
                            .foregroundStyle(.purple)
                        Text("Voice mode active — speak anytime, or type below.")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
                HStack(alignment: .bottom, spacing: 8) {
                    TextField(
                        isBusy ? "Agent is busy..." : "Tell Skydive what to do next...",
                        text: $model.taskInput,
                        axis: .vertical
                    )
                    .lineLimit(1...3)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit(model.sendTask)
                    .disabled(isBusy)

                    Button(action: model.sendTask) {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.title2)
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(
                        (model.taskInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isBusy)
                            ? Color.secondary.opacity(0.4)
                            : Color.accentColor
                    )
                    .disabled(
                        model.taskInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isBusy
                    )
                }
            }
        }
        .padding(14)
        .frame(width: 380, height: model.question == nil ? 390 : 480)
        .background(.ultraThinMaterial)
    }
}

final class AgentMonitorController {
    private let model = AgentMonitorModel()
    private var panel: NSPanel?
    private let logURL: URL
    private var logOffset: UInt64 = 0
    private var partialLine = ""
    private var logTimer: Timer?
    var onSubmitTask: ((String) -> Void)? {
        didSet { model.submitTask = onSubmitTask }
    }
    var onModeChange: ((InputMode) -> Void)? {
        didSet { model.onModeChange = onModeChange }
    }

    init(logPath: String) {
        logURL = URL(fileURLWithPath: logPath)
    }

    func show() {
        let panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 380, height: 390),
            styleMask: [.titled, .closable, .utilityWindow, .nonactivatingPanel, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        panel.title = "Skydive Activity"
        panel.titlebarAppearsTransparent = true
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.hidesOnDeactivate = false
        panel.sharingType = .none
        panel.becomesKeyOnlyIfNeeded = true
        panel.isReleasedWhenClosed = false
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.contentView = NSHostingView(rootView: AgentMonitorView(model: model))
        panel.center()
        panel.orderFrontRegardless()
        self.panel = panel

        logTimer = Timer.scheduledTimer(withTimeInterval: 0.4, repeats: true) { [weak self] _ in
            self?.readNewOutput()
        }
    }

    func updateStatus(_ status: String) {
        DispatchQueue.main.async {
            self.model.updateStatus(status)
            self.panel?.ignoresMouseEvents = false
            self.panel?.orderFrontRegardless()
        }
    }

    func requestInput(for question: String, completion: @escaping (String?) -> Void) {
        DispatchQueue.main.async {
            self.model.showQuestion(question, completion: completion)
            self.panel?.ignoresMouseEvents = false
            self.panel?.orderFrontRegardless()
        }
    }

    private func readNewOutput() {
        guard FileManager.default.fileExists(atPath: logURL.path) else { return }
        do {
            let attributes = try FileManager.default.attributesOfItem(atPath: logURL.path)
            let size = (attributes[.size] as? NSNumber)?.uint64Value ?? 0
            if size < logOffset {
                logOffset = 0
                partialLine = ""
                model.logLines = []
            }
            guard size > logOffset else { return }

            let file = try FileHandle(forReadingFrom: logURL)
            defer { try? file.close() }
            try file.seek(toOffset: logOffset)
            let data = try file.readToEnd() ?? Data()
            logOffset += UInt64(data.count)

            let text = partialLine + String(decoding: data, as: UTF8.self)
            let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
            partialLine = String(lines.last ?? "")
            let completedLines = lines.dropLast().map { rawLine -> String in
                let line = String(rawLine).trimmingCharacters(in: .whitespacesAndNewlines)
                return line.count > 240 ? String(line.prefix(237)) + "..." : line
            }.filter { !$0.isEmpty }
            if !completedLines.isEmpty {
                model.logLines = Array((model.logLines + completedLines).suffix(6))
            }
        } catch {
            model.logLines = ["Output log unavailable: \(error.localizedDescription)"]
        }
    }
}
