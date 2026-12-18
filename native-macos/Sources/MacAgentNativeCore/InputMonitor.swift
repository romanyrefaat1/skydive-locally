import AppKit
import Carbon.HIToolbox
import Foundation

/// Monitors physical user keyboard/mouse input and the global emergency stop hotkey (Cmd+Shift+Esc).
/// Synthetic CGEvents tagged with `NativeActionExecutor.agentEventUserData` are ignored.
public final class InputMonitor {
    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private let suppressLock = NSLock()
    private var suppressUntil: Date = .distantPast

    public var onUserInput: ((String) -> Void)?
    public var onEmergencyStop: (() -> Void)?

    public init() {}

    public func setSuppressed(_ suppressed: Bool, graceSeconds: TimeInterval = 0.25) {
        suppressLock.lock()
        suppressUntil = suppressed ? .distantFuture : Date().addingTimeInterval(graceSeconds)
        suppressLock.unlock()
    }

    private func isSuppressed() -> Bool {
        suppressLock.lock()
        let active = Date() < suppressUntil
        suppressLock.unlock()
        return active
    }

    deinit {
        stop()
    }

    public func start() {
        let mask: CGEventMask = (1 << CGEventType.keyDown.rawValue)
            | (1 << CGEventType.leftMouseDown.rawValue)
            | (1 << CGEventType.rightMouseDown.rawValue)

        let callback: CGEventTapCallBack = { _, type, event, refcon in
            guard let refcon else { return Unmanaged.passUnretained(event) }
            let monitor = Unmanaged<InputMonitor>.fromOpaque(refcon).takeUnretainedValue()

            // Ignore synthetic events emitted by our own agent.
            let userData = event.getIntegerValueField(.eventSourceUserData)
            if userData == NativeActionExecutor.agentEventUserData {
                return Unmanaged.passUnretained(event)
            }

            if type == .keyDown {
                let keyCode = event.getIntegerValueField(.keyboardEventKeycode)
                let flags = event.flags
                let isCmdShiftEsc = keyCode == Int64(kVK_Escape)
                    && flags.contains(.maskCommand)
                    && flags.contains(.maskShift)
                if isCmdShiftEsc {
                    monitor.onEmergencyStop?()
                    return Unmanaged.passUnretained(event)
                }
                if !monitor.isSuppressed() {
                    monitor.onUserInput?("keyboard")
                }
            } else if type == .leftMouseDown || type == .rightMouseDown {
                if !monitor.isSuppressed() {
                    monitor.onUserInput?("mouse")
                }
            }

            return Unmanaged.passUnretained(event)
        }

        let refcon = Unmanaged.passUnretained(self).toOpaque()
        if let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: callback,
            userInfo: refcon
        ) {
            eventTap = tap
            let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
            runLoopSource = source
            CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
            CGEvent.tapEnable(tap: tap, enable: true)
        }
    }

    public func stop() {
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
        }
        if let source = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
        }
        eventTap = nil
        runLoopSource = nil
    }
}
