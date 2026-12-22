import AppKit
import ApplicationServices
import CoreGraphics
import Foundation

/// Continuous macOS Accessibility observer.
/// Subscribes to AXObserver notifications on the focused application and falls back
/// to an on-demand refresh when notifications are unavailable or throttled.
public final class AccessibilityObserver {
    private var currentObserver: AXObserver?
    private var observedPid: pid_t = 0
    private var manualAxEnabledPids: Set<pid_t> = []
    private var elementCache: [String: AXUIElement] = [:]
    private var lastSnapshot: UiSnapshotDTO?
    private let lock = NSLock()
    private let captureLock = NSLock()
    private var pendingDebounce: DispatchWorkItem?
    private let maxDepth = 32
    // Include non-actionable Finder/table rows and their visible text descendants.
    private let maxElements = 240

    public var onSnapshotChanged: ((UiSnapshotDTO) -> Void)?

    public init() {
        NSWorkspace.shared.notificationCenter.addObserver(
            self,
            selector: #selector(handleActiveAppChanged(_:)),
            name: NSWorkspace.didActivateApplicationNotification,
            object: nil
        )
        attachToFrontmostApp()
    }

    deinit {
        NSWorkspace.shared.notificationCenter.removeObserver(self)
        detachObserver()
    }

    @objc private func handleActiveAppChanged(_ notification: Notification) {
        attachToFrontmostApp()
        let snap = captureSnapshot(fromNotification: true)
        onSnapshotChanged?(snap)
    }

    public func element(for id: String) -> AXUIElement? {
        lock.lock()
        defer { lock.unlock() }
        return elementCache[id]
    }

    public func elementDTO(for id: String) -> UiElementDTO? {
        lock.lock()
        defer { lock.unlock() }
        return lastSnapshot?.elements.first(where: { $0.id == id })
    }

    public func getSnapshot(forceRefresh: Bool) -> UiSnapshotDTO {
        lock.lock()
        let cached = lastSnapshot
        lock.unlock()

        if !forceRefresh, let cached {
            return cached
        }
        lock.lock()
        pendingDebounce?.cancel()
        pendingDebounce = nil
        lock.unlock()
        return captureSnapshot(fromNotification: false)
    }

    private func attachToFrontmostApp() {
        guard let app = NSWorkspace.shared.frontmostApplication else { return }
        let pid = app.processIdentifier
        if pid == observedPid { return }

        detachObserver()
        observedPid = pid

        var observer: AXObserver?
        let callback: AXObserverCallback = { _, _, _, refcon in
            guard let refcon else { return }
            let me = Unmanaged<AccessibilityObserver>.fromOpaque(refcon).takeUnretainedValue()
            me.scheduleDebouncedCapture()
        }

        if AXObserverCreate(pid, callback, &observer) == .success, let observer {
            let appElement = AXUIElementCreateApplication(pid)
            let refcon = Unmanaged.passUnretained(self).toOpaque()
            let notifications: [CFString] = [
                kAXFocusedWindowChangedNotification as CFString,
                kAXFocusedUIElementChangedNotification as CFString,
                kAXWindowCreatedNotification as CFString,
                kAXUIElementDestroyedNotification as CFString,
                kAXValueChangedNotification as CFString,
                kAXTitleChangedNotification as CFString,
                kAXLayoutChangedNotification as CFString,
            ]
            for notif in notifications {
                AXObserverAddNotification(observer, appElement, notif, refcon)
            }
            CFRunLoopAddSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .defaultMode)
            currentObserver = observer
        }
    }

    private func scheduleDebouncedCapture() {
        lock.lock()
        pendingDebounce?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            let snap = self.captureSnapshot(fromNotification: true)
            self.onSnapshotChanged?(snap)
        }
        pendingDebounce = work
        lock.unlock()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.18, execute: work)
    }

    private func detachObserver() {
        lock.lock()
        pendingDebounce?.cancel()
        pendingDebounce = nil
        lock.unlock()
        if let observer = currentObserver {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .defaultMode)
            currentObserver = nil
        }
        observedPid = 0
    }

    public func captureSnapshot(fromNotification: Bool) -> UiSnapshotDTO {
        captureLock.lock()
        defer { captureLock.unlock() }
        let nowMs = UInt64(Date().timeIntervalSince1970 * 1000)
        guard let app = NSWorkspace.shared.frontmostApplication else {
            return UiSnapshotDTO(
                timestamp_ms: nowMs,
                app_name: "Unknown",
                bundle_id: "",
                pid: 0,
                window_title: nil,
                window_bounds: nil,
                elements: [],
                from_notification: fromNotification
            )
        }

        let pid = app.processIdentifier
        let appEl = AXUIElementCreateApplication(pid)
        let isFirstAttachForPid = !manualAxEnabledPids.contains(pid)
        _ = AXUIElementSetAttributeValue(appEl, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        _ = AXUIElementSetAttributeValue(appEl, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
        if isFirstAttachForPid {
            manualAxEnabledPids.insert(pid)
            if !(app.bundleIdentifier ?? "").hasPrefix("com.apple.") {
                // Give Electron/Chromium apps a brief window to hydrate their AX tree after enabling manual AX.
                usleep(120_000)
            }
        }
        let focusedWin: AXUIElement? = copyAttr(appEl, kAXFocusedWindowAttribute as CFString)
            ?? copyAttr(appEl, kAXMainWindowAttribute as CFString)
            ?? (copyAttr(appEl, kAXWindowsAttribute as CFString) as [AXUIElement]?)?.first
        var windowTitle: String? = focusedWin.flatMap { copyAttr($0, kAXTitleAttribute as CFString) }

        let winBounds = focusedWin.flatMap { extractBounds($0) }
        var webAreaBounds: RectDTO? = nil
        var pageReadyState: String? = nil
        var collected: [UiElementDTO] = []
        var newMap: [String: AXUIElement] = [:]

        if let win = focusedWin {
            // If this is a browser or Electron app with an active AXWebArea, prioritize visible page elements
            // while keeping window/tab/address-bar controls compact.
            if let webArea = findFocusedWebArea(in: win, depth: 0, winBounds: winBounds) {
                let webBounds = extractBounds(webArea) ?? winBounds
                webAreaBounds = webBounds
                var loadedRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(webArea, "AXLoaded" as CFString, &loadedRef) == .success,
                   let isLoaded = loadedRef as? Bool {
                    pageReadyState = isLoaded ? "complete" : "loading"
                }
                // 1. Collect compact chrome controls (max 14) outside AXWebArea (tabs, address bar, toolbar)
                traverse(
                    element: win,
                    pid: pid,
                    path: "0",
                    depth: 0,
                    maxTraverseDepth: 6,
                    maxCollect: 14,
                    winBounds: winBounds,
                    skipWebAreas: true,
                    collected: &collected,
                    map: &newMap
                )
                // 2. Breadth-first traverse active AXWebArea so deep Electron/DOMs aren't starved by sidebars.
                traverseBfs(
                    root: webArea,
                    pid: pid,
                    rootPath: "web",
                    maxTraverseDepth: maxDepth,
                    maxCollect: maxElements,
                    winBounds: webBounds,
                    collected: &collected,
                    map: &newMap
                )
            } else {
                traverseBfs(
                    root: win,
                    pid: pid,
                    rootPath: "0",
                    maxTraverseDepth: maxDepth,
                    maxCollect: maxElements,
                    winBounds: winBounds,
                    collected: &collected,
                    map: &newMap
                )
            }
        }

        if (app.bundleIdentifier ?? "") == "com.apple.Safari" {
            let safariDom = captureSafariDom(webAreaBounds: webAreaBounds, winBounds: winBounds)
            if !safariDom.readyState.isEmpty {
                pageReadyState = safariDom.readyState
            }
            if let docTitle = safariDom.title,
               !docTitle.isEmpty,
               (windowTitle == nil || windowTitle?.isEmpty == true || windowTitle == "Untitled") {
                windowTitle = docTitle
            }
            for domEl in safariDom.elements {
                let duplicate = collected.contains { existing in
                    let sameText = (existing.label ?? existing.title ?? "").lowercased()
                        == (domEl.label ?? domEl.title ?? "").lowercased()
                    guard sameText, let eb = existing.bounds, let db = domEl.bounds else { return false }
                    let ecx = eb.x + eb.width / 2.0
                    let ecy = eb.y + eb.height / 2.0
                    let dcx = db.x + db.width / 2.0
                    let dcy = db.y + db.height / 2.0
                    return abs(ecx - dcx) < 12 && abs(ecy - dcy) < 12
                }
                if !duplicate {
                    collected.append(domEl)
                }
            }
        }

        let visibleWindows = listVisibleWindows(excludingPid: pid)
        let snap = UiSnapshotDTO(
            timestamp_ms: nowMs,
            app_name: app.localizedName ?? "Unknown",
            bundle_id: app.bundleIdentifier ?? "",
            pid: pid,
            window_title: windowTitle,
            window_bounds: winBounds,
            elements: collected,
            from_notification: fromNotification,
            visible_windows: visibleWindows,
            page_ready_state: pageReadyState
        )

        lock.lock()
        self.elementCache = newMap
        self.lastSnapshot = snap
        lock.unlock()

        return snap
    }

    private func listVisibleWindows(excludingPid: Int32) -> [VisibleWindowDTO] {
        guard let rawList = CGWindowListCopyWindowInfo(
            [.optionOnScreenOnly, .excludeDesktopElements],
            kCGNullWindowID
        ) as? [[String: Any]] else {
            return []
        }
        var seen = Set<String>()
        var result: [VisibleWindowDTO] = []
        for info in rawList {
            let layer = (info[kCGWindowLayer as String] as? Int) ?? 0
            if layer != 0 { continue }
            guard let pidNum = info[kCGWindowOwnerPID as String] as? Int32, pidNum != excludingPid else {
                continue
            }
            let title = (info[kCGWindowName as String] as? String)?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if title.isEmpty { continue }
            let ownerName = (info[kCGWindowOwnerName as String] as? String) ?? ""
            let bundleId = NSRunningApplication(processIdentifier: pidNum)?.bundleIdentifier ?? ""
            if bundleId.isEmpty { continue }
            let dedupKey = "\(bundleId)|\(title)"
            if seen.contains(dedupKey) { continue }
            seen.insert(dedupKey)
            result.append(VisibleWindowDTO(
                app_name: ownerName,
                bundle_id: bundleId,
                window_title: title
            ))
            if result.count >= 10 { break }
        }
        return result
    }

    private func isVisible(_ bounds: RectDTO?, within winBounds: RectDTO?) -> Bool {
        guard let b = bounds else { return true }
        if b.width <= 1 || b.height <= 1 { return false }
        guard let w = winBounds else { return true }
        let horizOverlap = (b.x + b.width) > w.x && b.x < (w.x + w.width)
        let vertOverlap = (b.y + b.height) > w.y && b.y < (w.y + w.height)
        return horizOverlap && vertOverlap
    }

    private func findFocusedWebArea(in element: AXUIElement, depth: Int, winBounds: RectDTO?) -> AXUIElement? {
        if depth > 8 { return nil }
        let role: String = copyAttr(element, kAXRoleAttribute as CFString) ?? ""
        if role == "AXWebArea" {
            let b = extractBounds(element)
            if isVisible(b, within: winBounds) {
                return element
            }
            return nil
        }
        if let children: [AXUIElement] = copyAttr(element, kAXChildrenAttribute as CFString) {
            for child in children {
                if let found = findFocusedWebArea(in: child, depth: depth + 1, winBounds: winBounds) {
                    return found
                }
            }
        }
        return nil
    }

    private func clampText(_ s: String?, limit: Int = 100) -> String? {
        guard let s, !s.isEmpty else { return nil }
        let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return nil }
        return trimmed.count > limit ? String(trimmed.prefix(limit)) + "…" : trimmed
    }

    private func traverse(
        element: AXUIElement,
        pid: pid_t,
        path: String,
        depth: Int,
        maxTraverseDepth: Int,
        maxCollect: Int,
        winBounds: RectDTO?,
        skipWebAreas: Bool,
        parentContext: String? = nil,
        collected: inout [UiElementDTO],
        map: inout [String: AXUIElement]
    ) {
        if depth > maxTraverseDepth || collected.count >= maxCollect { return }

        let role: String = copyAttr(element, kAXRoleAttribute as CFString) ?? "AXUnknown"
        if skipWebAreas && role == "AXWebArea" { return }
        if role == "AXRulerMarker" || role == "AXGrowArea" || role == "AXScrollBar" || role == "AXSplitter" || role == "AXBusyIndicator" {
            return
        }

        let elBounds = extractBounds(element)
        let isContainerRole = role == "AXGroup"
            || role == "AXGenericElement"
            || role == "AXWebArea"
            || role == "AXScrollArea"
            || role == "AXSplitGroup"
            || role == "AXLayoutArea"
            || role == "AXSection"
            || role == "AXList"
            || role == "AXTable"
        let visible = depth == 0 || isVisible(elBounds, within: winBounds)
        if !visible && !isContainerRole { return }

        let subrole: String? = copyAttr(element, kAXSubroleAttribute as CFString)
        let title = clampText(copyAttr(element, kAXTitleAttribute as CFString))
        let label = clampText(copyAttr(element, kAXDescriptionAttribute as CFString))
        let identifier: String? = copyAttr(element, kAXIdentifierAttribute as CFString)
        let enabled: Bool = copyAttr(element, kAXEnabledAttribute as CFString) ?? true
        let focused: Bool = copyAttr(element, kAXFocusedAttribute as CFString) ?? false
        let valueStr = clampText(extractValue(element))
        let actions = extractActions(element)
        let selected = extractBoolean(element, kAXSelectedAttribute as CFString)
        let checked = (role == "AXCheckBox" || role == "AXRadioButton")
            ? extractBoolean(element, kAXValueAttribute as CFString) : nil
        let expanded = extractBoolean(element, kAXExpandedAttribute as CFString)
        let pressed = extractBoolean(element, "AXPressed" as CFString)

        let isTextInput = role == "AXTextField"
            || role == "AXTextArea"
            || role == "AXComboBox"
            || role == "AXSearchField"
        let hasDescriptor = title != nil || label != nil || valueStr != nil || (identifier != nil && !(identifier?.isEmpty ?? true))
        let inStructuredList = (parentContext ?? "").localizedCaseInsensitiveContains("list")
            || (parentContext ?? "").localizedCaseInsensitiveContains("sidebar")
            || (parentContext ?? "").localizedCaseInsensitiveContains("row")
        let isStructuredContent = hasDescriptor && (
            role == "AXRow"
            || role == "AXCell"
            || role == "AXColumn"
            || role == "AXHeader"
            || role == "AXOutlineRow"
            || role == "AXListItem"
            || (role == "AXStaticText" && inStructuredList)
        )

        let isRelevant = focused
            || isTextInput
            || isStructuredContent
            || (enabled && (
                actions.contains("AXPress")
                || role == "AXButton"
                || role == "AXMenuItem"
                || role == "AXCheckBox"
                || role == "AXRadioButton"
                || role == "AXPopUpButton"
                || role == "AXLink"
                || role == "AXTab"
            ) && (hasDescriptor || role == "AXButton"))

        if isRelevant && visible {
            let id = StableId.make(
                pid: pid,
                role: role,
                identifier: identifier,
                title: title,
                path: path
            )
            let dto = UiElementDTO(
                id: id,
                role: role,
                subrole: subrole,
                title: title,
                label: label,
                value: valueStr,
                identifier: identifier,
                bounds: elBounds,
                enabled: enabled,
                focused: focused,
                actions: actions,
                parent_context: parentContext,
                selected: selected,
                checked: checked,
                expanded: expanded,
                pressed: pressed
            )
            collected.append(dto)
            map[id] = element
        }

        let semanticContainer: String? = {
            let baseName: String?
            switch role {
            case "AXWebArea": baseName = "webpage"
            case "AXToolbar": baseName = "toolbar"
            case "AXMenu", "AXMenuBar": baseName = "menu"
            case "AXSheet", "AXDialog": baseName = "dialog"
            case "AXOutline": baseName = "sidebar"
            case "AXTable", "AXList": baseName = "list"
            case "AXRow", "AXOutlineRow", "AXListItem": baseName = "row"
            case "AXTabGroup": baseName = "tabs"
            default: baseName = nil
            }
            guard let base = baseName else { return nil }
            if let ctxTitle = title ?? label, !ctxTitle.isEmpty, ctxTitle.count <= 32 {
                return "\(base): \(ctxTitle)"
            }
            return base
        }()
        let nextParentContext = semanticContainer ?? parentContext

        if let children: [AXUIElement] = copyAttr(element, kAXChildrenAttribute as CFString) {
            for (idx, child) in children.enumerated() {
                if collected.count >= maxCollect { break }
                traverse(
                    element: child,
                    pid: pid,
                    path: "\(path).\(idx)",
                    depth: depth + 1,
                    maxTraverseDepth: maxTraverseDepth,
                    maxCollect: maxCollect,
                    winBounds: winBounds,
                    skipWebAreas: skipWebAreas,
                    parentContext: nextParentContext,
                    collected: &collected,
                    map: &map
                )
            }
        }
    }

    private func traverseBfs(
        root: AXUIElement,
        pid: pid_t,
        rootPath: String,
        maxTraverseDepth: Int,
        maxCollect: Int,
        winBounds: RectDTO?,
        collected: inout [UiElementDTO],
        map: inout [String: AXUIElement]
    ) {
        var queue: [(element: AXUIElement, path: String, depth: Int, parentContext: String?)] = [
            (root, rootPath, 0, nil)
        ]
        var cursor = 0
        let maxVisitedNodes = 2_000
        while cursor < queue.count && collected.count < maxCollect && cursor < maxVisitedNodes {
            let item = queue[cursor]
            cursor += 1
            if item.depth > maxTraverseDepth { continue }

            let role: String = copyAttr(item.element, kAXRoleAttribute as CFString) ?? "AXUnknown"
            if role == "AXRulerMarker" || role == "AXGrowArea" || role == "AXScrollBar" || role == "AXSplitter" || role == "AXBusyIndicator" {
                continue
            }

            let elBounds = extractBounds(item.element)
            let isContainerRole = role == "AXGroup"
                || role == "AXGenericElement"
                || role == "AXWebArea"
                || role == "AXScrollArea"
                || role == "AXSplitGroup"
                || role == "AXLayoutArea"
                || role == "AXSection"
                || role == "AXList"
                || role == "AXTable"
            let visible = item.depth == 0 || isVisible(elBounds, within: winBounds)
            if !visible && !isContainerRole { continue }

            let subrole: String? = copyAttr(item.element, kAXSubroleAttribute as CFString)
            let title = clampText(copyAttr(item.element, kAXTitleAttribute as CFString))
            let label = clampText(copyAttr(item.element, kAXDescriptionAttribute as CFString))
            let identifier: String? = copyAttr(item.element, kAXIdentifierAttribute as CFString)
            let enabled: Bool = copyAttr(item.element, kAXEnabledAttribute as CFString) ?? true
            let focused: Bool = copyAttr(item.element, kAXFocusedAttribute as CFString) ?? false
            let valueStr = clampText(extractValue(item.element))
            let actions = extractActions(item.element)
            let selected = extractBoolean(item.element, kAXSelectedAttribute as CFString)
            let checked = (role == "AXCheckBox" || role == "AXRadioButton")
                ? extractBoolean(item.element, kAXValueAttribute as CFString) : nil
            let expanded = extractBoolean(item.element, kAXExpandedAttribute as CFString)
            let pressed = extractBoolean(item.element, "AXPressed" as CFString)

            let isTextInput = role == "AXTextField"
                || role == "AXTextArea"
                || role == "AXComboBox"
                || role == "AXSearchField"
            let hasDescriptor = title != nil || label != nil || valueStr != nil || (identifier != nil && !(identifier?.isEmpty ?? true))
            let inStructuredList = (item.parentContext ?? "").localizedCaseInsensitiveContains("list")
                || (item.parentContext ?? "").localizedCaseInsensitiveContains("sidebar")
                || (item.parentContext ?? "").localizedCaseInsensitiveContains("row")
            let isStructuredContent = hasDescriptor && (
                role == "AXRow"
                || role == "AXCell"
                || role == "AXColumn"
                || role == "AXHeader"
                || role == "AXOutlineRow"
                || (role == "AXStaticText" && inStructuredList)
            )

            let isRelevant = focused
                || isTextInput
                || isStructuredContent
                || (enabled && (
                    actions.contains("AXPress")
                    || role == "AXButton"
                    || role == "AXMenuItem"
                    || role == "AXCheckBox"
                    || role == "AXRadioButton"
                    || role == "AXPopUpButton"
                    || role == "AXLink"
                    || role == "AXTab"
                ) && (hasDescriptor || role == "AXButton"))

            if isRelevant && visible {
                let id = StableId.make(
                    pid: pid,
                    role: role,
                    identifier: identifier,
                    title: title,
                    path: item.path
                )
                let dto = UiElementDTO(
                    id: id,
                    role: role,
                    subrole: subrole,
                    title: title,
                    label: label,
                    value: valueStr,
                    identifier: identifier,
                    bounds: elBounds,
                    enabled: enabled,
                    focused: focused,
                    actions: actions,
                    parent_context: item.parentContext,
                    selected: selected,
                    checked: checked,
                    expanded: expanded,
                    pressed: pressed
                )
                collected.append(dto)
                map[id] = item.element
            }

            let semanticContainer: String? = {
                let baseName: String?
                switch role {
                case "AXWebArea": baseName = "webpage"
                case "AXToolbar": baseName = "toolbar"
                case "AXMenu", "AXMenuBar": baseName = "menu"
                case "AXSheet", "AXDialog": baseName = "dialog"
                case "AXOutline": baseName = "sidebar"
                case "AXTable", "AXList": baseName = "list"
                case "AXRow", "AXOutlineRow", "AXListItem": baseName = "row"
                case "AXTabGroup": baseName = "tabs"
                default: baseName = nil
                }
                guard let base = baseName else { return nil }
                if let ctxTitle = title ?? label, !ctxTitle.isEmpty, ctxTitle.count <= 32 {
                    return "\(base): \(ctxTitle)"
                }
                return base
            }()
            let nextParentContext = semanticContainer ?? item.parentContext

            if item.depth < maxTraverseDepth,
               let children: [AXUIElement] = copyAttr(item.element, kAXChildrenAttribute as CFString) {
                for (idx, child) in children.enumerated() {
                    if queue.count >= maxVisitedNodes { break }
                    queue.append((child, "\(item.path).\(idx)", item.depth + 1, nextParentContext))
                }
            }
        }
    }


    public func listMenuItems() -> [MenuItemDTO] {
        guard let app = NSWorkspace.shared.frontmostApplication else { return [] }
        let appEl = AXUIElementCreateApplication(app.processIdentifier)
        guard let menuBar: AXUIElement = copyAttr(appEl, kAXMenuBarAttribute as CFString),
              let menus: [AXUIElement] = copyAttr(menuBar, kAXChildrenAttribute as CFString) else {
            return []
        }
        var items: [MenuItemDTO] = []
        for menu in menus {
            guard let menuTitle: String = copyAttr(menu, kAXTitleAttribute as CFString),
                  menuTitle != "Apple",
                  let subMenus: [AXUIElement] = copyAttr(menu, kAXChildrenAttribute as CFString) else { continue }
            for sub in subMenus {
                guard let children: [AXUIElement] = copyAttr(sub, kAXChildrenAttribute as CFString) else { continue }
                for child in children {
                    if items.count >= 120 { return items }
                    guard let title: String = copyAttr(child, kAXTitleAttribute as CFString),
                          !title.isEmpty else { continue }
                    let enabled: Bool = copyAttr(child, kAXEnabledAttribute as CFString) ?? true
                    items.append(MenuItemDTO(title: title, path: [menuTitle, title], enabled: enabled))
                }
            }
        }
        return items
    }

    public func findMenuItem(path: [String]) -> AXUIElement? {
        guard path.count >= 2,
              let app = NSWorkspace.shared.frontmostApplication else { return nil }
        let appEl = AXUIElementCreateApplication(app.processIdentifier)
        guard let menuBar: AXUIElement = copyAttr(appEl, kAXMenuBarAttribute as CFString),
              let menus: [AXUIElement] = copyAttr(menuBar, kAXChildrenAttribute as CFString) else {
            return nil
        }
        for menu in menus {
            guard let menuTitle: String = copyAttr(menu, kAXTitleAttribute as CFString),
                  menuTitle.caseInsensitiveCompare(path[0]) == .orderedSame,
                  let subMenus: [AXUIElement] = copyAttr(menu, kAXChildrenAttribute as CFString) else { continue }
            for sub in subMenus {
                guard let children: [AXUIElement] = copyAttr(sub, kAXChildrenAttribute as CFString) else { continue }
                for child in children {
                    if let title: String = copyAttr(child, kAXTitleAttribute as CFString),
                       title.caseInsensitiveCompare(path[1]) == .orderedSame {
                        return child
                    }
                }
            }
        }
        return nil
    }

    private func copyAttr<T>(_ el: AXUIElement, _ attr: CFString) -> T? {
        var value: AnyObject?
        guard AXUIElementCopyAttributeValue(el, attr, &value) == .success else { return nil }
        return value as? T
    }

    private func extractValue(_ el: AXUIElement) -> String? {
        var value: AnyObject?
        guard AXUIElementCopyAttributeValue(el, kAXValueAttribute as CFString, &value) == .success else {
            return nil
        }
        if let s = value as? String { return String(s.prefix(120)) }
        if let n = value as? NSNumber { return n.stringValue }
        return nil
    }

    private func extractBoolean(_ el: AXUIElement, _ attr: CFString) -> Bool? {
        var value: AnyObject?
        guard AXUIElementCopyAttributeValue(el, attr, &value) == .success,
              let value else { return nil }
        if let number = value as? NSNumber {
            let integer = number.intValue
            guard integer == 0 || integer == 1 else { return nil }
            return integer == 1
        }
        if let string = value as? String {
            switch string.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            case "1", "true", "yes", "on", "selected": return true
            case "0", "false", "no", "off", "": return false
            default: return nil
            }
        }
        return nil
    }

    private func extractActions(_ el: AXUIElement) -> [String] {
        var names: CFArray?
        guard AXUIElementCopyActionNames(el, &names) == .success, let list = names as? [String] else {
            return []
        }
        return list
    }

    private func extractBounds(_ el: AXUIElement) -> RectDTO? {
        var posVal: AnyObject?
        var sizeVal: AnyObject?
        guard AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &posVal) == .success,
              AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &sizeVal) == .success,
              let posAX = posVal,
              let sizeAX = sizeVal else {
            return nil
        }
        var pt = CGPoint.zero
        var sz = CGSize.zero
        guard AXValueGetValue(posAX as! AXValue, .cgPoint, &pt),
              AXValueGetValue(sizeAX as! AXValue, .cgSize, &sz) else {
            return nil
        }
        return RectDTO(x: pt.x, y: pt.y, width: sz.width, height: sz.height)
    }

    private func captureSafariDom(webAreaBounds: RectDTO?, winBounds: RectDTO?) -> (readyState: String, title: String?, elements: [UiElementDTO]) {
        let js = #"""
        (function(){
          var out = [];
          var vh = window.innerHeight || 900;
          var vw = window.innerWidth || 1440;
          if (window.location.hostname.indexOf('google.') !== -1 && window.location.pathname === '/search') {
            var h3s = document.querySelectorAll('#rso a h3, #search a h3');
            var seenHref = new Set();
            for (var j = 0; j < h3s.length && out.length < 5; j++) {
              var a = h3s[j].closest('a');
              if (!a) continue;
              if (a.closest('#tads, #bottomads, #taw, #rhs, [data-text-ad], [data-ad-slot], .uEierd, .commercial-unit-desktop-top, .commercial-unit-desktop-rhs')) continue;
              var href = (a.getAttribute('href') || '').toLowerCase();
              if (!href || href.indexOf('/aclk') !== -1 || href.indexOf('googleadservices.com') !== -1 || href.indexOf('adurl=') !== -1 || seenHref.has(href)) continue;
              var card = a.closest('div[data-hveid], div.g, div.MjjYud') || a.parentElement;
              if (card) {
                var badges = card.querySelectorAll('span, div[role="text"]');
                var isAd = false;
                for (var b = 0; b < badges.length; b++) {
                  var bt = (badges[b].innerText || '').trim();
                  if (bt === 'Sponsored' || bt === 'Ad' || bt === 'Ads') { isAd = true; break; }
                }
                if (isAd) continue;
              }
              var rr = a.getBoundingClientRect();
              if (rr.width < 6 || rr.height < 6 || rr.bottom <= 0 || rr.top >= vh) continue;
              var title = (h3s[j].innerText || '').replace(/\s+/g, ' ').trim();
              if (!title) continue;
              seenHref.add(href);
              out.push({ role: 'search_result', label: title.slice(0, 80), x: Math.round(rr.left), y: Math.round(rr.top), w: Math.round(rr.width), h: Math.round(rr.height), focused: false });
            }
          }
          var sel = 'a,button,input,textarea,select,[role="button"],[role="textbox"],[role="searchbox"],[role="combobox"],[role="listbox"],[role="option"],[role="menuitem"],[role="tab"],[role="switch"],[role="checkbox"],[role="radio"],[role="link"],[aria-haspopup],[contenteditable="true"],[contenteditable=""],[contenteditable="plaintext-only"]';
          var dialogs = Array.prototype.slice.call(document.querySelectorAll('[role="menu"],[role="listbox"],[role="dialog"],[aria-modal="true"]')).filter(function(d){
            var dr = d.getBoundingClientRect();
            var ds = window.getComputedStyle(d);
            return dr.width > 40 && dr.height > 40 && ds.display !== 'none' && ds.visibility !== 'hidden';
          });
          var rootEls = [];
          if (dialogs.length > 0) {
            var topDialog = dialogs[dialogs.length - 1];
            rootEls = Array.prototype.slice.call(topDialog.querySelectorAll(sel));
          }
          var allEls = Array.prototype.slice.call(document.querySelectorAll(sel));
          var els = rootEls.concat(allEls);
          var seenEls = new Set();
          for (var i = 0; i < els.length && out.length < 60; i++) {
            var el = els[i];
            if (seenEls.has(el)) continue;
            seenEls.add(el);
            if (el.closest('[aria-hidden="true"]')) continue;
            var r = el.getBoundingClientRect();
            if (r.width < 6 || r.height < 6 || r.bottom <= 0 || r.top >= vh || r.right <= 0 || r.left >= vw) continue;
            var style = window.getComputedStyle(el);
            if (style.visibility === 'hidden' || style.display === 'none' || style.opacity === '0') continue;
            var isFocused = (document.activeElement === el || (el.isContentEditable && document.activeElement && el.contains(document.activeElement)));
            var lblBy = '';
            var lblIds = el.getAttribute('aria-labelledby');
            if (lblIds) {
              lblBy = lblIds.split(/\s+/).map(function(id){ var n = document.getElementById(id); return n ? (n.innerText || n.textContent || '') : ''; }).join(' ');
            }
            var label = (el.getAttribute('aria-label') || el.getAttribute('aria-placeholder') || el.getAttribute('placeholder') || el.getAttribute('data-placeholder') || lblBy || el.getAttribute('title') || el.innerText || el.value || '').replace(/\s+/g, ' ').trim();
            if (!label && isFocused) label = 'focused input';
            if (!label && (el.getAttribute('aria-haspopup') || el.hasAttribute('aria-expanded'))) label = 'menu button';
            if (!label) continue;
            if (label.length > 80) label = label.slice(0, 80);
            var rawRole = (el.getAttribute('role') || '').toLowerCase();
            var tag = el.tagName.toLowerCase();
            var role = rawRole || (el.isContentEditable ? 'textbox' : tag);
            if (tag === 'select' || el.getAttribute('aria-haspopup')) {
              if (!rawRole) role = (tag === 'select') ? 'select' : 'combobox';
            }
            var valStr = '';
            if (tag === 'input' || tag === 'textarea') {
              var itype = (el.getAttribute('type') || '').toLowerCase();
              if (itype !== 'password' && typeof el.value === 'string' && el.value.length > 0) {
                valStr = el.value.slice(0, 120);
              }
            } else if (el.isContentEditable) {
              var ce = (el.innerText || '').replace(/\s+/g, ' ').trim();
              if (ce.length > 0 && ce !== label) valStr = ce.slice(0, 120);
            }
            out.push({
              role: role,
              label: label,
              value: valStr,
              x: Math.round(r.left),
              y: Math.round(r.top),
              w: Math.round(r.width),
              h: Math.round(r.height),
              focused: isFocused,
              parentContext: (function(node){
                var cur = node.parentElement;
                var landmarkTags = { form: 'form', nav: 'nav', header: 'header', footer: 'footer', main: 'main', aside: 'aside', dialog: 'dialog' };
                var landmarkRoles = { search: 'search', navigation: 'nav', dialog: 'dialog', toolbar: 'toolbar', menu: 'menu', banner: 'header', main: 'main', complementary: 'sidebar' };
                while (cur && cur.tagName && cur.tagName.toLowerCase() !== 'body') {
                  var lr = (cur.getAttribute('role') || '').toLowerCase();
                  var lt = cur.tagName.toLowerCase();
                  var found = landmarkRoles[lr] || landmarkTags[lt] || '';
                  if (found) {
                    var al = (cur.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
                    return al && al.length <= 32 ? ('webpage > ' + found + ': ' + al) : ('webpage > ' + found);
                  }
                  cur = cur.parentElement;
                }
                return 'webpage';
              })(el)
            });
          }
          var ch = Math.max(0, (window.outerHeight || 0) - vh); return JSON.stringify({ readyState: document.readyState || '', title: document.title || '', vw: vw, chromeH: ch, elements: out });
        })()
        """#
        let escapedJs = js
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
        let appleScriptSource = """
        tell application "Safari"
            if (count of windows) > 0 then
                do JavaScript "\(escapedJs)" in current tab of front window
            end if
        end tell
        """
        guard let script = NSAppleScript(source: appleScriptSource) else {
            return ("", nil, [])
        }
        var errInfo: NSDictionary?
        let descriptor = script.executeAndReturnError(&errInfo)
        if errInfo != nil {
            return ("", nil, [])
        }
        guard let jsonStr = descriptor.stringValue,
              let data = jsonStr.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return ("", nil, [])
        }
        let readyState = (obj["readyState"] as? String) ?? ""
        let docTitle = obj["title"] as? String
        let jsVw = (obj["vw"] as? Double) ?? 0
        let jsChromeH = (obj["chromeH"] as? Double) ?? 72
        let webOrigin = webAreaBounds.map { CGPoint(x: $0.x, y: $0.y) }
            ?? CGPoint(x: winBounds?.x ?? 0, y: (winBounds?.y ?? 0) + jsChromeH)
        let rawScale = (jsVw > 100 && (webAreaBounds?.width ?? 0) > 100)
            ? ((webAreaBounds!.width) / jsVw)
            : 1.0
        let scale = min(max(rawScale, 0.4), 3.0)
        let rawEls = (obj["elements"] as? [[String: Any]]) ?? []
        var dtos: [UiElementDTO] = []
        var domOccurrence: [String: Int] = [:]
        for item in rawEls {
            guard let label = item["label"] as? String,
                  let x = item["x"] as? Double,
                  let y = item["y"] as? Double,
                  let w = item["w"] as? Double,
                  let h = item["h"] as? Double else { continue }
            let role = (item["role"] as? String) ?? "dom"
            let focused = (item["focused"] as? Bool) ?? false
            let parentCtx = (item["parentContext"] as? String) ?? "webpage"
            let rawVal = (item["value"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            let val = (rawVal?.isEmpty == false) ? rawVal : nil
            let fullRole = "DOM:\(role)"
            let occKey = "\(fullRole)|\(label.lowercased())|\(parentCtx.lowercased())"
            let occ = domOccurrence[occKey, default: 0]
            domOccurrence[occKey] = occ + 1
            let domId = StableId.makeDom(role: fullRole, label: label, parentContext: parentCtx, occurrence: occ)
            dtos.append(UiElementDTO(
                id: domId,
                role: fullRole,
                subrole: nil,
                title: label,
                label: label,
                value: val,
                identifier: nil,
                bounds: RectDTO(
                    x: webOrigin.x + x * scale,
                    y: webOrigin.y + y * scale,
                    width: w * scale,
                    height: h * scale
                ),
                enabled: true,
                focused: focused,
                actions: ["AXPress"],
                parent_context: parentCtx
            ))
        }
        return (readyState, docTitle, dtos)
    }
}
