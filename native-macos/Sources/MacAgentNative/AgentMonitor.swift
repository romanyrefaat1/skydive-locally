import AppKit
import SwiftUI

final class AgentMonitorModel: ObservableObject {
    @Published var state = "idle"
    @Published var activity = "Waiting for a task"
    @Published var messageHeading: String?
    @Published var message = ""
    @Published var question: String?
    @Published var answer = ""
    @Published var logLines: [String] = []
    @Published var input = ""
    @Published var taskInput = ""
    var submitInput: ((String?) -> Void)?
    var submitTask: ((String) -> Void)?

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
        state = "idle"
        activity = "Question cancelled"
        messageHeading = "Question cancelled"
    }
}

private struct AgentMonitorView: View {
    @ObservedObject var model: AgentMonitorModel

    private var stateColor: Color {
        switch model.state {
        case "question": .orange
        case "reply", "ready": .green
        case "watching": .orange
        case "error": .red
        default: .blue
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Circle()
                    .fill(stateColor)
                    .frame(width: 10, height: 10)
                VStack(alignment: .leading, spacing: 3) {
                    Text(model.state.capitalized)
                        .font(.headline)
                    Text(model.activity)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
                Spacer(minLength: 0)
            }

            if let heading = model.messageHeading, !model.message.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    Text(heading.uppercased())
                        .font(.caption.weight(.bold))
                        .foregroundStyle(model.state == "question" ? .orange : .blue)
                    Text(model.message)
                        .font(.title3.weight(.semibold))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)

                    if model.question != nil {
                        TextField("Type your answer", text: $model.input, axis: .vertical)
                            .lineLimit(1...4)
                            .textFieldStyle(.roundedBorder)
                            .onSubmit(model.sendAnswer)
                        HStack {
                            Button("Cancel") { model.cancelQuestion() }
                                .keyboardShortcut(.cancelAction)
                            Spacer()
                            Button("Send answer") { model.sendAnswer() }
                                .keyboardShortcut(.defaultAction)
                                .disabled(model.input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                    }
                }
                .padding(12)
                .background(model.state == "question" ? Color.orange.opacity(0.12) : Color.blue.opacity(0.08))
                .clipShape(RoundedRectangle(cornerRadius: 12))
            }

            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Text("LATEST OUTPUT")
                        .font(.caption.weight(.bold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text("last 3")
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                }
                ForEach(Array(model.logLines.enumerated()), id: \.offset) { item in
                    Text(item.element)
                        .font(.system(.caption, design: .monospaced))
                        .lineLimit(2)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                if model.logLines.isEmpty {
                    Text("Agent output will appear here")
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                }
            }

            VStack(alignment: .leading, spacing: 7) {
                Text("NEW TASK")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(.secondary)
                HStack(alignment: .bottom, spacing: 8) {
                    TextField("Tell Skydive what to do next...", text: $model.taskInput, axis: .vertical)
                        .lineLimit(1...3)
                        .textFieldStyle(.roundedBorder)
                        .onSubmit(model.sendTask)
                        .disabled(model.state == "working" || model.state == "question")
                    Button("Send", action: model.sendTask)
                        .keyboardShortcut(.defaultAction)
                        .disabled(
                            model.taskInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                || model.state == "working"
                                || model.state == "question"
                        )
                }
            }

            Spacer(minLength: 0)
        }
        .padding(16)
        .frame(width: 360, height: model.question == nil ? 380 : 470)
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

    init(logPath: String) {
        logURL = URL(fileURLWithPath: logPath)
    }

    func show() {
        let panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 380, height: 320),
            styleMask: [.titled, .closable, .utilityWindow, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.title = "Skydive Activity"
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.hidesOnDeactivate = false
        panel.sharingType = .none
        panel.becomesKeyOnlyIfNeeded = true
        panel.isReleasedWhenClosed = false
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
            let state = status.split(separator: "|", maxSplits: 1).first
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() } ?? ""
            self.panel?.ignoresMouseEvents = (state == "working" || state == "watching")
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
                model.logLines = Array((model.logLines + completedLines).suffix(3))
            }
        } catch {
            model.logLines = ["Output log unavailable: \(error.localizedDescription)"]
        }
    }
}
