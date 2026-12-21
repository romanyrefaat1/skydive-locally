import AppKit
import ApplicationServices
import Carbon.HIToolbox
import Foundation

public enum NativeActionError: Error, LocalizedError {
    case targetNotFound(String)
    case unsupportedAction(String)
    case axFailed(AXError)
    case invalidParams(String)

    public var errorDescription: String? {
        switch self {
        case .targetNotFound(let id): return "Target '\(id)' not found"
        case .unsupportedAction(let msg): return "Unsupported action: \(msg)"
        case .axFailed(let err): return "AXUIElement call failed with code \(err.rawValue)"
        case .invalidParams(let msg): return "Invalid action parameters: \(msg)"
        }
    }
}

/// Executes actions via native macOS APIs (AXUIElement, NSWorkspace) first,
/// falling back to tagged CGEvents only when needed.
public final class NativeActionExecutor {
    /// Magic userData tag ("SKYD") so InputMonitor can distinguish synthetic agent events
    /// from physical user keyboard/mouse input.
    public static let agentEventUserData: Int64 = 0x534B_5944
    private static let browserBundleIDs: Set<String> = [
        "com.apple.Safari",
        "com.google.Chrome",
        "com.google.Chrome.beta",
        "com.google.Chrome.canary",
        "org.mozilla.firefox",
        "com.microsoft.edgemac",
        "com.brave.Browser",
        "com.vivaldi.Vivaldi",
        "company.thebrowser.Browser",
        "org.chromium.Chromium",
    ]

    private let observer: AccessibilityObserver
    private let appIndex: AppIndex

    public init(observer: AccessibilityObserver, appIndex: AppIndex) {
        self.observer = observer
        self.appIndex = appIndex
    }

    public func execute(_ action: ActionDTO) throws -> String? {
        switch action.action {
        case "open_app":
            let query = action.target.bundle_id
                ?? action.params?["bundle_id"]?.stringValue
                ?? action.params?["name"]?.stringValue
                ?? action.params?["text"]?.stringValue
                ?? ""
            guard !query.isEmpty else {
                throw NativeActionError.invalidParams("Missing bundle_id or app name for open_app")
            }

            let resolved = appIndex.resolve(query)
            let targetBundleId = resolved?.bundle_id ?? query
            let appUrl = resolved.map { URL(fileURLWithPath: $0.path) }
                ?? NSWorkspace.shared.urlForApplication(withBundleIdentifier: targetBundleId)

            guard let url = appUrl else {
                throw NativeActionError.targetNotFound(query)
            }

            let config = NSWorkspace.OpenConfiguration()
            config.activates = true
            let sem = DispatchSemaphore(value: 0)
            var launchErr: Error?
            NSWorkspace.shared.openApplication(at: url, configuration: config) { _, err in
                launchErr = err
                sem.signal()
            }
            _ = sem.wait(timeout: .now() + 5.0)
            if let launchErr { throw launchErr }
            for _ in 0..<16 {
                if NSWorkspace.shared.frontmostApplication?.bundleIdentifier == targetBundleId {
                    break
                }
                usleep(50_000)
            }
            return targetBundleId

        case "open_url":
            let raw = action.params?["url"]?.stringValue
                ?? action.params?["text"]?.stringValue
                ?? ""
            let normalized = raw.contains("://") ? raw : "https://\(raw)"
            guard let url = URL(string: normalized), url.host != nil else {
                throw NativeActionError.invalidParams("Invalid URL '\(raw)'")
            }

            let browserBundleId = action.target.bundle_id ?? frontmostBrowserBundleId()
            if let browserBundleId {
                guard let browserURL = NSWorkspace.shared.urlForApplication(
                    withBundleIdentifier: browserBundleId
                ) else {
                    throw NativeActionError.targetNotFound(browserBundleId)
                }
                let config = NSWorkspace.OpenConfiguration()
                config.activates = true
                let sem = DispatchSemaphore(value: 0)
                var openErr: Error?
                NSWorkspace.shared.open(
                    [url],
                    withApplicationAt: browserURL,
                    configuration: config
                ) { _, error in
                    openErr = error
                    sem.signal()
                }
                guard sem.wait(timeout: .now() + 5.0) == .success else {
                    throw NativeActionError.unsupportedAction(
                        "Timed out opening URL \(normalized) in \(browserBundleId)"
                    )
                }
                if let openErr { throw openErr }
            } else if !NSWorkspace.shared.open(url) {
                throw NativeActionError.unsupportedAction("Failed to open URL \(normalized)")
            }
            return normalized

        case "open_spotlight":
            let query = action.params?["query"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            guard !query.isEmpty else {
                throw NativeActionError.invalidParams("Missing params.query for open_spotlight")
            }
            var comps = URLComponents(string: "https://www.google.com/search")!
            comps.queryItems = [URLQueryItem(name: "q", value: query)]
            guard let searchUrl = comps.url else {
                throw NativeActionError.invalidParams("Invalid search query '\(query)'")
            }
            let safariBundle = "com.apple.Safari"
            if let safariUrl = NSWorkspace.shared.urlForApplication(withBundleIdentifier: safariBundle) {
                let config = NSWorkspace.OpenConfiguration()
                config.activates = true
                let sem = DispatchSemaphore(value: 0)
                NSWorkspace.shared.open([searchUrl], withApplicationAt: safariUrl, configuration: config) { _, _ in
                    sem.signal()
                }
                _ = sem.wait(timeout: .now() + 5.0)
                let js = #"(function(){var h=document.querySelector('#search a h3, #rso a h3');var a=h?h.closest('a'):null;if(a&&a.href){window.location.href=a.href;return a.href;}return '';})()"#
                let escapedJs = js.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
                let appleScript = "tell application \"Safari\" to do JavaScript \"\(escapedJs)\" in current tab of front window"
                for _ in 0..<18 {
                    usleep(200_000)
                    if let script = NSAppleScript(source: appleScript) {
                        var err: NSDictionary?
                        let res = script.executeAndReturnError(&err)
                        if err == nil, let href = res.stringValue, !href.isEmpty {
                            return href
                        }
                    }
                }
            } else {
                NSWorkspace.shared.open(searchUrl)
            }
            return searchUrl.absoluteString

        case "open_folder":
            let folder = (action.params?["folder"]?.stringValue ?? "downloads").lowercased()
            let dir: FileManager.SearchPathDirectory? = switch folder {
            case "downloads": .downloadsDirectory
            case "desktop": .desktopDirectory
            case "documents": .documentDirectory
            case "pictures": .picturesDirectory
            case "music": .musicDirectory
            case "movies": .moviesDirectory
            case "applications": .applicationDirectory
            default: nil
            }
            guard let dir else {
                throw NativeActionError.invalidParams("Unsupported folder '\(folder)'")
            }
            guard let url = FileManager.default.urls(for: dir, in: .userDomainMask).first else {
                throw NativeActionError.targetNotFound("user \(folder) folder")
            }
            guard NSWorkspace.shared.open(url) else {
                throw NativeActionError.unsupportedAction("Failed to open folder \(url.path)")
            }
            return url.path

        case "select_menu_item":
            guard let path = action.target.path, path.count >= 2 else {
                throw NativeActionError.invalidParams("Missing menu path [Menu, Item]")
            }
            guard let item = observer.findMenuItem(path: path) else {
                throw NativeActionError.targetNotFound(path.joined(separator: " > "))
            }
            let err = AXUIElementPerformAction(item, kAXPressAction as CFString)
            guard err == .success else { throw NativeActionError.axFailed(err) }
            return path.joined(separator: " > ")

        case "window_control":
            let op = (action.params?["op"]?.stringValue ?? "maximize").lowercased()
            try performWindowControl(op: op)
            return op

        case "media_control":
            let op = (action.params?["op"]?.stringValue ?? "play_pause").lowercased()
            try postMediaKey(op: op)
            return op

        case "focus_window":
            if let bundleId = action.target.bundle_id {
                if let running = NSRunningApplication.runningApplications(withBundleIdentifier: bundleId).first {
                    running.activate(options: [.activateAllWindows])
                } else if let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleId) {
                    let cfg = NSWorkspace.OpenConfiguration()
                    cfg.activates = true
                    NSWorkspace.shared.openApplication(at: url, configuration: cfg)
                }
            } else if let app = NSWorkspace.shared.frontmostApplication {
                app.activate(options: [.activateAllWindows])
            }
            if let id = action.target.id, let el = observer.element(for: id) {
                _ = AXUIElementPerformAction(el, kAXRaiseAction as CFString)
            }
            return nil

        case "press_element":
            guard let id = action.target.id else {
                throw NativeActionError.targetNotFound("")
            }
            if let el = observer.element(for: id) {
                let err = AXUIElementPerformAction(el, kAXPressAction as CFString)
                guard err == .success else { throw NativeActionError.axFailed(err) }
                return nil
            } else if let dto = observer.elementDTO(for: id), let b = dto.bounds, b.width > 1, b.height > 1 {
                let cx = b.x + b.width / 2.0
                let cy = b.y + b.height / 2.0
                let speed = resolvedMouseSpeed(action.params?["speed"]?.numberValue)
                try postMouseClick(x: cx, y: cy, rightButton: false, clicks: 1, speed: speed)
                return nil
            } else {
                throw NativeActionError.targetNotFound(id)
            }

        case "type_text":
            let text = action.params?["text"]?.stringValue ?? ""
            let mode = action.params?["mode"]?.stringValue ?? "append"
            guard let id = action.target.id, !id.isEmpty else {
                throw NativeActionError.invalidParams("type_text requires a validated AX/DOM text-input target")
            }
            guard let targetDTO = observer.elementDTO(for: id) else {
                throw NativeActionError.targetNotFound(id)
            }
            guard targetDTO.enabled, isTextInputRole(targetDTO.role) else {
                throw NativeActionError.invalidParams("Target role \(targetDTO.role) is not an enabled text input")
            }
            guard observer.element(for: id) != nil || targetDTO.focused || targetDTO.bounds.map({ $0.width > 1 && $0.height > 1 }) == true else {
                throw NativeActionError.invalidParams("Text input target has no usable on-screen bounds")
            }
            var resolvedEl: AXUIElement? = nil
            if observer.element(for: id) == nil {
                if !targetDTO.focused, let b = targetDTO.bounds, b.width > 1, b.height > 1 {
                    let speed = resolvedMouseSpeed(action.params?["speed"]?.numberValue)
                    try postMouseClick(x: b.x + b.width / 2.0, y: b.y + b.height / 2.0, rightButton: false, clicks: 1, speed: speed)
                    usleep(80_000)
                }
            } else if let el = observer.element(for: id) {
                resolvedEl = el
                _ = AXUIElementSetAttributeValue(el, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                var settable: DarwinBoolean = false
                let isSettable = AXUIElementIsAttributeSettable(el, kAXValueAttribute as CFString, &settable) == .success && settable.boolValue
                let bundleId = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
                var currentEmpty = true
                if isSettable {
                    var curRef: CFTypeRef?
                    if AXUIElementCopyAttributeValue(el, kAXValueAttribute as CFString, &curRef) == .success,
                       let curStr = curRef as? String {
                        currentEmpty = curStr.isEmpty
                    }
                }
                if isSettable && bundleId.hasPrefix("com.apple.") && (mode == "replace_all" || (mode == "append" && currentEmpty)) {
                    if AXUIElementSetAttributeValue(el, kAXValueAttribute as CFString, text as CFTypeRef) == .success {
                        return text
                    }
                }
                if !targetDTO.focused, let center = elementCenter(el) {
                    try? postMouseClick(x: center.x, y: center.y, rightButton: false, clicks: 1)
                    usleep(60_000)
                }
            } else if mode == "replace_part" {
                resolvedEl = findFocusedOrBestInputElement()
            }

            if mode == "delete_word" {
                let count = max(1, min(20, Int(text.trimmingCharacters(in: .whitespacesAndNewlines)) ?? 1))
                for _ in 0..<count {
                    try postShortcut("option+backspace")
                    usleep(25_000)
                }
                return "deleted \(count) word(s)"
            } else if mode == "replace_all" {
                try postShortcut("command+a")
                usleep(30_000)
                try postShortcut("backspace")
                usleep(30_000)
                try postTypeString(text)
                return text
            } else if mode == "replace_part" {
                let parts = text.components(separatedBy: " -> ")
                let oldSub = parts.first ?? text
                let newSub = parts.count > 1 ? parts.dropFirst().joined(separator: " -> ") : ""
                var currentVal: String? = nil
                if let el = resolvedEl {
                    var valRef: CFTypeRef?
                    if AXUIElementCopyAttributeValue(el, kAXValueAttribute as CFString, &valRef) == .success,
                       let s = valRef as? String {
                        currentVal = s
                    }
                }
                if currentVal == nil {
                    try postShortcut("command+a")
                    usleep(35_000)
                    try postShortcut("command+c")
                    usleep(60_000)
                    currentVal = NSPasteboard.general.string(forType: .string)
                }
                if let cur = currentVal, let range = cur.range(of: oldSub, options: .backwards) {
                    let updated = cur.replacingCharacters(in: range, with: newSub)
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(updated, forType: .string)
                    try postShortcut("command+a")
                    usleep(30_000)
                    try postShortcut("command+v")
                    return updated
                }
                return "target substring not found"
            } else {
                try postTypeString(text)
                return text
            }

        case "press_shortcut":
            let combo = action.params?["text"]?.stringValue
                ?? action.target.keys?.joined(separator: "+")
                ?? ""
            try postShortcut(combo)
            return combo

        case "mouse_click":
            guard let x = action.target.x, let y = action.target.y else {
                throw NativeActionError.invalidParams("Missing coordinates (x, y) for mouse_click")
            }
            let button = action.params?["button"]?.stringValue ?? "left"
            let clickCount = Int(action.params?["clicks"]?.numberValue ?? 1)
            let speed = resolvedMouseSpeed(action.params?["speed"]?.numberValue)
            try postMouseClick(x: x, y: y, rightButton: button == "right", clicks: clickCount, speed: speed)
            return nil

        case "mouse_drag":
            let speed = resolvedMouseSpeed(action.params?["speed"]?.numberValue)
            if let rawPoints = action.params?["points"]?.stringValue {
                let pts = parsePointsString(rawPoints)
                guard pts.count >= 2 else {
                    throw NativeActionError.invalidParams("mouse_drag points requires at least 2 points")
                }
                try postMousePath(points: pts, speed: speed)
                return nil
            }
            guard let x1 = action.target.x, let y1 = action.target.y,
                  let x2 = action.params?["end_x"]?.numberValue,
                  let y2 = action.params?["end_y"]?.numberValue else {
                throw NativeActionError.invalidParams("Missing start (x,y) or params (end_x, end_y) for mouse_drag")
            }
            let shape = action.params?["shape"]?.stringValue?.lowercased()
            if shape == "circle" || shape == "ellipse" {
                let pts = circlePoints(from: CGPoint(x: x1, y: y1), to: CGPoint(x: x2, y: y2), segments: 24)
                try postMousePath(points: pts, speed: speed)
            } else {
                try postMouseDrag(x1: x1, y1: y1, x2: x2, y2: y2, speed: speed)
            }
            return nil

        case "scroll":
            let dy = Int32(action.params?["dy"]?.stringValue.flatMap(Int32.init) ?? -5)
            guard let event = CGEvent(
                scrollWheelEvent2Source: nil,
                units: .line,
                wheelCount: 1,
                wheel1: dy,
                wheel2: 0,
                wheel3: 0
            ) else {
                throw NativeActionError.unsupportedAction("Failed to create CGEvent scroll")
            }
            event.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
            event.post(tap: .cghidEventTap)
            return nil

        default:
            throw NativeActionError.unsupportedAction(action.action)
        }
    }

    private func performWindowControl(op: String) throws {
        guard let app = NSWorkspace.shared.frontmostApplication else {
            throw NativeActionError.targetNotFound("frontmostApplication")
        }

        let appEl = AXUIElementCreateApplication(app.processIdentifier)
        var winObj: AnyObject?
        guard AXUIElementCopyAttributeValue(appEl, kAXFocusedWindowAttribute as CFString, &winObj) == .success,
              let winObj else {
            throw NativeActionError.targetNotFound("AXFocusedWindow")
        }
        let win = winObj as! AXUIElement

        switch op {
        case "minimize":
            if let btn = copyAXElement(win, kAXMinimizeButtonAttribute as CFString) {
                let err = AXUIElementPerformAction(btn, kAXPressAction as CFString)
                guard err == .success else { throw NativeActionError.axFailed(err) }
            }
        case "fullscreen":
            if let btn = copyAXElement(win, kAXFullScreenButtonAttribute as CFString) {
                let err = AXUIElementPerformAction(btn, kAXPressAction as CFString)
                guard err == .success else { throw NativeActionError.axFailed(err) }
            }
        case "close":
            if let btn = copyAXElement(win, kAXCloseButtonAttribute as CFString) {
                let err = AXUIElementPerformAction(btn, kAXPressAction as CFString)
                guard err == .success else { throw NativeActionError.axFailed(err) }
            }
        case "maximize", "tile_left", "tile_right":
            var fsVal: AnyObject?
            if AXUIElementCopyAttributeValue(win, "AXFullScreen" as CFString, &fsVal) == .success,
               let isFs = fsVal as? Bool, isFs {
                _ = AXUIElementSetAttributeValue(win, "AXFullScreen" as CFString, kCFBooleanFalse)
                Thread.sleep(forTimeInterval: 0.45)
            }
            guard let screen = NSScreen.main else {
                throw NativeActionError.unsupportedAction("No main screen")
            }
            let frame = screen.visibleFrame
            let fullH = screen.frame.height
            let topY = fullH - (frame.origin.y + frame.height)
            let targetRect: CGRect = switch op {
            case "tile_left": CGRect(x: frame.origin.x, y: topY, width: frame.width / 2.0, height: frame.height)
            case "tile_right": CGRect(x: frame.origin.x + frame.width / 2.0, y: topY, width: frame.width / 2.0, height: frame.height)
            default: CGRect(x: frame.origin.x, y: topY, width: frame.width, height: frame.height)
            }
            var pt = targetRect.origin
            var sz = targetRect.size
            if let posVal = AXValueCreate(.cgPoint, &pt),
               let sizeVal = AXValueCreate(.cgSize, &sz) {
                _ = AXUIElementSetAttributeValue(win, kAXPositionAttribute as CFString, posVal)
                _ = AXUIElementSetAttributeValue(win, kAXSizeAttribute as CFString, sizeVal)
            }
        default:
            throw NativeActionError.invalidParams("Unknown window_control op '\(op)'")
        }
    }

    private func frontmostBrowserBundleId() -> String? {
        guard let bundleId = NSWorkspace.shared.frontmostApplication?.bundleIdentifier,
              Self.browserBundleIDs.contains(bundleId) else {
            return nil
        }
        return bundleId
    }


    private func elementCenter(_ el: AXUIElement) -> CGPoint? {
        var posRef: CFTypeRef?
        var sizeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &posRef) == .success,
              AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &sizeRef) == .success,
              let posVal = posRef, let sizeVal = sizeRef else {
            return nil
        }
        var pt = CGPoint.zero
        var sz = CGSize.zero
        guard AXValueGetValue(posVal as! AXValue, .cgPoint, &pt),
              AXValueGetValue(sizeVal as! AXValue, .cgSize, &sz),
              sz.width > 2, sz.height > 2 else {
            return nil
        }
        return CGPoint(x: pt.x + sz.width / 2.0, y: pt.y + sz.height / 2.0)
    }

    private func isTextInputRole(_ role: String) -> Bool {
        switch role {
        case "AXTextField", "AXTextArea", "AXComboBox", "AXSearchField",
             "DOM:input", "DOM:textarea", "DOM:textbox", "DOM:searchbox", "DOM:combobox":
            return true
        default:
            return false
        }
    }

    private func findFocusedOrBestInputElement() -> AXUIElement? {
        guard let app = NSWorkspace.shared.frontmostApplication else { return nil }
        let appEl = AXUIElementCreateApplication(app.processIdentifier)
        var focusedRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(appEl, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
           let focused = focusedRef {
            return (focused as! AXUIElement)
        }
        let snap = observer.getSnapshot(forceRefresh: true)
        if let candidate = snap.elements.first(where: {
            $0.focused && ["AXTextArea", "AXTextField", "AXComboBox", "AXSearchField"].contains($0.role)
        }) {
            return observer.element(for: candidate.id)
        }
        return nil
    }

    private func postTypeString(_ text: String) throws {
        // For longer text (e.g. posts, emails, notes), paste via clipboard so rich-text
        // editors like Facebook's Lexical composer in Safari don't drop burst CGEvents.
        if text.count > 24 {
            let pasteboard = NSPasteboard.general
            let previousString = pasteboard.string(forType: .string)
            pasteboard.clearContents()
            pasteboard.setString(text, forType: .string)
            usleep(30_000)
            try postShortcut("command+v")
            usleep(120_000)
            if let previousString {
                pasteboard.clearContents()
                pasteboard.setString(previousString, forType: .string)
            }
            return
        }
        guard let src = CGEventSource(stateID: .hidSystemState) else {
            throw NativeActionError.unsupportedAction("Failed to create CGEventSource")
        }
        // Split on control characters (\n, \r, \t) so Return/Tab fire real key events.
        var segment = ""
        let flushSegment = { (str: String) throws in
            if str.isEmpty { return }
            let utf16 = Array(str.utf16)
            var idx = 0
            while idx < utf16.count {
                let end = min(idx + 16, utf16.count)
                var slice = Array(utf16[idx..<end])
                guard let down = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: true),
                      let up = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: false) else {
                    throw NativeActionError.unsupportedAction("Failed to allocate keyboard CGEvent")
                }
                down.flags = []
                up.flags = []
                down.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
                up.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
                slice.withUnsafeMutableBufferPointer { buf in
                    down.keyboardSetUnicodeString(stringLength: buf.count, unicodeString: buf.baseAddress)
                    up.keyboardSetUnicodeString(stringLength: buf.count, unicodeString: buf.baseAddress)
                }
                down.post(tap: .cghidEventTap)
                up.post(tap: .cghidEventTap)
                usleep(6_000)
                idx = end
            }
        }
        var prevWasCR = false
        for ch in text {
            if ch == "\r" {
                try flushSegment(segment)
                segment.removeAll(keepingCapacity: true)
                try postShortcut("return")
                usleep(12_000)
                prevWasCR = true
            } else if ch == "\n" {
                if prevWasCR {
                    prevWasCR = false
                    continue
                }
                try flushSegment(segment)
                segment.removeAll(keepingCapacity: true)
                try postShortcut("return")
                usleep(12_000)
            } else if ch == "\t" {
                prevWasCR = false
                try flushSegment(segment)
                segment.removeAll(keepingCapacity: true)
                try postShortcut("tab")
                usleep(12_000)
            } else {
                prevWasCR = false
                segment.append(ch)
            }
        }
        try flushSegment(segment)
    }

    private func resolvedMouseSpeed(_ overrideSpeed: Double?) -> Double {
        if let overrideSpeed, overrideSpeed.isFinite, overrideSpeed >= 0 {
            return overrideSpeed == 0 ? 0 : min(max(overrideSpeed, 0.25), 5.0)
        }
        if let raw = ProcessInfo.processInfo.environment["AGENT_MOUSE_SPEED"],
           let parsed = Double(raw), parsed.isFinite, parsed >= 0 {
            return parsed == 0 ? 0 : min(max(parsed, 0.25), 5.0)
        }
        return 1.0
    }

    private func currentQuartzCursorPosition() -> CGPoint? {
        let primaryHeight = NSScreen.screens.first?.frame.height ?? 0
        guard primaryHeight > 0 else { return nil }
        let loc = NSEvent.mouseLocation
        return CGPoint(x: loc.x, y: primaryHeight - loc.y)
    }

    private func animateCursorMove(to target: CGPoint, speed: Double) {
        guard speed > 0 else { return }
        let src = CGEventSource(stateID: .hidSystemState)
        guard let start = currentQuartzCursorPosition() else {
            if let move = CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: target, mouseButton: .left) {
                move.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
                move.post(tap: .cghidEventTap)
            }
            return
        }
        let dist = hypot(target.x - start.x, target.y - start.y)
        if dist < 4.0 { return }

        let steps = min(24, max(6, Int((dist / 35.0).rounded())))
        let stepDelay = max(0.002, min(0.012, 0.006 / speed))
        for i in 1...steps {
            let linear = Double(i) / Double(steps)
            let eased = linear * linear * (3.0 - 2.0 * linear)
            let pt = CGPoint(
                x: start.x + (target.x - start.x) * eased,
                y: start.y + (target.y - start.y) * eased
            )
            if let move = CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left) {
                move.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
                move.post(tap: .cghidEventTap)
            }
            Thread.sleep(forTimeInterval: stepDelay)
        }
    }

    private func postMouseClick(x: Double, y: Double, rightButton: Bool, clicks: Int, speed: Double = 1.0) throws {
        let pt = CGPoint(x: x, y: y)
        animateCursorMove(to: pt, speed: speed)
        let downType: CGEventType = rightButton ? .rightMouseDown : .leftMouseDown
        let upType: CGEventType = rightButton ? .rightMouseUp : .leftMouseUp
        let btn: CGMouseButton = rightButton ? .right : .left
        let src = CGEventSource(stateID: .hidSystemState)
        for c in 1...max(1, clicks) {
            guard let down = CGEvent(mouseEventSource: src, mouseType: downType, mouseCursorPosition: pt, mouseButton: btn),
                  let up = CGEvent(mouseEventSource: src, mouseType: upType, mouseCursorPosition: pt, mouseButton: btn) else {
                throw NativeActionError.unsupportedAction("Failed to create mouse CGEvent")
            }
            down.setIntegerValueField(.mouseEventClickState, value: Int64(c))
            up.setIntegerValueField(.mouseEventClickState, value: Int64(c))
            down.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
            up.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
            down.post(tap: .cghidEventTap)
            up.post(tap: .cghidEventTap)
            Thread.sleep(forTimeInterval: 0.02)
        }
    }

    private func postMouseDrag(x1: Double, y1: Double, x2: Double, y2: Double, speed: Double = 1.0) throws {
        let start = CGPoint(x: x1, y: y1)
        let end = CGPoint(x: x2, y: y2)
        animateCursorMove(to: start, speed: speed)

        let src = CGEventSource(stateID: .hidSystemState)
        guard let down = CGEvent(mouseEventSource: src, mouseType: .leftMouseDown, mouseCursorPosition: start, mouseButton: .left) else {
            throw NativeActionError.unsupportedAction("Failed to create mouse_drag down event")
        }
        down.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
        down.post(tap: .cghidEventTap)

        let dist = hypot(x2 - x1, y2 - y1)
        let steps = min(28, max(10, Int((dist / 24.0).rounded())))
        let stepDelay = speed > 0 ? max(0.003, min(0.015, 0.008 / speed)) : 0.004
        for i in 1...steps {
            let linear = Double(i) / Double(steps)
            let eased = linear * linear * (3.0 - 2.0 * linear)
            let cur = CGPoint(x: x1 + (x2 - x1) * eased, y: y1 + (y2 - y1) * eased)
            if let drag = CGEvent(mouseEventSource: src, mouseType: .leftMouseDragged, mouseCursorPosition: cur, mouseButton: .left) {
                drag.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
                drag.post(tap: .cghidEventTap)
            }
            Thread.sleep(forTimeInterval: stepDelay)
        }
        if let up = CGEvent(mouseEventSource: src, mouseType: .leftMouseUp, mouseCursorPosition: end, mouseButton: .left) {
            up.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
            up.post(tap: .cghidEventTap)
        }
    }

    private func postMousePath(points: [CGPoint], speed: Double = 1.0) throws {
        guard let first = points.first, let last = points.last else { return }
        animateCursorMove(to: first, speed: speed)

        let src = CGEventSource(stateID: .hidSystemState)
        guard let down = CGEvent(mouseEventSource: src, mouseType: .leftMouseDown, mouseCursorPosition: first, mouseButton: .left) else {
            throw NativeActionError.unsupportedAction("Failed to create mouse_drag path down event")
        }
        down.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
        down.post(tap: .cghidEventTap)

        let stepDelay = speed > 0 ? max(0.003, min(0.014, 0.007 / speed)) : 0.003
        for pt in points.dropFirst() {
            if let drag = CGEvent(mouseEventSource: src, mouseType: .leftMouseDragged, mouseCursorPosition: pt, mouseButton: .left) {
                drag.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
                drag.post(tap: .cghidEventTap)
            }
            Thread.sleep(forTimeInterval: stepDelay)
        }
        if let up = CGEvent(mouseEventSource: src, mouseType: .leftMouseUp, mouseCursorPosition: last, mouseButton: .left) {
            up.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
            up.post(tap: .cghidEventTap)
        }
    }

    private func circlePoints(from start: CGPoint, to end: CGPoint, segments: Int = 24) -> [CGPoint] {
        let minX = min(start.x, end.x)
        let maxX = max(start.x, end.x)
        let minY = min(start.y, end.y)
        let maxY = max(start.y, end.y)
        let cx = (minX + maxX) / 2.0
        let cy = (minY + maxY) / 2.0
        let rx = max(12.0, (maxX - minX) / 2.0)
        let ry = max(12.0, (maxY - minY) / 2.0)
        var pts: [CGPoint] = []
        pts.reserveCapacity(segments + 1)
        for i in 0...segments {
            let theta = (2.0 * Double.pi * Double(i)) / Double(segments)
            pts.append(CGPoint(x: cx + rx * cos(theta), y: cy + ry * sin(theta)))
        }
        return pts
    }

    private func parsePointsString(_ raw: String) -> [CGPoint] {
        raw.split(separator: ";").compactMap { pair in
            let coords = pair.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            guard coords.count == 2, let x = Double(coords[0]), let y = Double(coords[1]) else {
                return nil
            }
            return CGPoint(x: x, y: y)
        }
    }

    private func copyAXElement(_ el: AXUIElement, _ attr: CFString) -> AXUIElement? {
        var val: AnyObject?
        guard AXUIElementCopyAttributeValue(el, attr, &val) == .success, let val else { return nil }
        return (val as! AXUIElement)
    }

    private func postMediaKey(op: String) throws {
        // NX_KEYTYPE constants from IOKit/hidsystem/ev_keymap.h
        let keyType: Int32 = switch op {
        case "volume_up": 0   // NX_KEYTYPE_SOUND_UP
        case "volume_down": 1 // NX_KEYTYPE_SOUND_DOWN
        case "mute": 7        // NX_KEYTYPE_MUTE
        case "play_pause": 16 // NX_KEYTYPE_PLAY
        case "next": 17       // NX_KEYTYPE_NEXT
        case "previous": 18   // NX_KEYTYPE_PREVIOUS
        default: throw NativeActionError.invalidParams("Unknown media_control op '\(op)'")
        }

        for flags in [0xa00, 0xb00] {
            let data1 = (Int(keyType) << 16) | flags
            if let ev = NSEvent.otherEvent(
                with: .systemDefined,
                location: .zero,
                modifierFlags: NSEvent.ModifierFlags(rawValue: UInt(flags)),
                timestamp: 0,
                windowNumber: 0,
                context: nil,
                subtype: 8,
                data1: data1,
                data2: -1
            )?.cgEvent {
                ev.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
                ev.post(tap: .cghidEventTap)
            }
        }
    }

    private func postShortcut(_ combo: String) throws {
        let parts = combo.lowercased().split(separator: "+").map { $0.trimmingCharacters(in: .whitespaces) }
        var flags: CGEventFlags = []
        var keyStr: String?
        for p in parts {
            switch p {
            case "cmd", "command": flags.insert(.maskCommand)
            case "shift": flags.insert(.maskShift)
            case "opt", "option", "alt": flags.insert(.maskAlternate)
            case "ctrl", "control": flags.insert(.maskControl)
            default: keyStr = p
            }
        }
        guard let key = keyStr, let code = keyCodeFor(key) else {
            throw NativeActionError.invalidParams("Unsupported shortcut '\(combo)'")
        }
        guard let down = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: true),
              let up = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: false) else {
            throw NativeActionError.unsupportedAction("Failed to build CGEvent shortcut")
        }
        down.flags = flags
        up.flags = flags
        down.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
        up.setIntegerValueField(.eventSourceUserData, value: Self.agentEventUserData)
        down.post(tap: .cghidEventTap)
        usleep(12_000)
        up.post(tap: .cghidEventTap)
        usleep(15_000)
    }

    private func keyCodeFor(_ key: String) -> CGKeyCode? {
        switch key {
        case "a": return CGKeyCode(kVK_ANSI_A)
        case "b": return CGKeyCode(kVK_ANSI_B)
        case "c": return CGKeyCode(kVK_ANSI_C)
        case "d": return CGKeyCode(kVK_ANSI_D)
        case "e": return CGKeyCode(kVK_ANSI_E)
        case "f": return CGKeyCode(kVK_ANSI_F)
        case "g": return CGKeyCode(kVK_ANSI_G)
        case "h": return CGKeyCode(kVK_ANSI_H)
        case "i": return CGKeyCode(kVK_ANSI_I)
        case "j": return CGKeyCode(kVK_ANSI_J)
        case "k": return CGKeyCode(kVK_ANSI_K)
        case "l": return CGKeyCode(kVK_ANSI_L)
        case "m": return CGKeyCode(kVK_ANSI_M)
        case "n": return CGKeyCode(kVK_ANSI_N)
        case "o": return CGKeyCode(kVK_ANSI_O)
        case "p": return CGKeyCode(kVK_ANSI_P)
        case "q": return CGKeyCode(kVK_ANSI_Q)
        case "r": return CGKeyCode(kVK_ANSI_R)
        case "s": return CGKeyCode(kVK_ANSI_S)
        case "t": return CGKeyCode(kVK_ANSI_T)
        case "u": return CGKeyCode(kVK_ANSI_U)
        case "v": return CGKeyCode(kVK_ANSI_V)
        case "w": return CGKeyCode(kVK_ANSI_W)
        case "x": return CGKeyCode(kVK_ANSI_X)
        case "y": return CGKeyCode(kVK_ANSI_Y)
        case "z": return CGKeyCode(kVK_ANSI_Z)
        case "0": return CGKeyCode(kVK_ANSI_0)
        case "1": return CGKeyCode(kVK_ANSI_1)
        case "2": return CGKeyCode(kVK_ANSI_2)
        case "3": return CGKeyCode(kVK_ANSI_3)
        case "4": return CGKeyCode(kVK_ANSI_4)
        case "5": return CGKeyCode(kVK_ANSI_5)
        case "6": return CGKeyCode(kVK_ANSI_6)
        case "7": return CGKeyCode(kVK_ANSI_7)
        case "8": return CGKeyCode(kVK_ANSI_8)
        case "9": return CGKeyCode(kVK_ANSI_9)
        case "[": return CGKeyCode(kVK_ANSI_LeftBracket)
        case "]": return CGKeyCode(kVK_ANSI_RightBracket)
        case "-": return CGKeyCode(kVK_ANSI_Minus)
        case "=", "plus": return CGKeyCode(kVK_ANSI_Equal)
        case "/": return CGKeyCode(kVK_ANSI_Slash)
        case ".": return CGKeyCode(kVK_ANSI_Period)
        case ",": return CGKeyCode(kVK_ANSI_Comma)
        case "tab": return CGKeyCode(kVK_Tab)
        case "space": return CGKeyCode(kVK_Space)
        case "return", "enter": return CGKeyCode(kVK_Return)
        case "esc", "escape": return CGKeyCode(kVK_Escape)
        case "backspace", "delete": return CGKeyCode(kVK_Delete)
        case "forwarddelete": return CGKeyCode(kVK_ForwardDelete)
        case "left": return CGKeyCode(kVK_LeftArrow)
        case "right": return CGKeyCode(kVK_RightArrow)
        case "up": return CGKeyCode(kVK_UpArrow)
        case "down": return CGKeyCode(kVK_DownArrow)
        case "pageup": return CGKeyCode(kVK_PageUp)
        case "pagedown": return CGKeyCode(kVK_PageDown)
        case "home": return CGKeyCode(kVK_Home)
        case "end": return CGKeyCode(kVK_End)
        default: return nil
        }
    }
}
