import ApplicationServices
import Foundation

public enum PermissionManager {
    /// Checks macOS Accessibility trust without prompting unless `promptIfNeeded` is true.
    /// Phase 1 only requires Accessibility; Screen Recording & Microphone stay false until Phases 3-4.
    public static func status(promptIfNeeded: Bool = false) -> PermissionStatusDTO {
        let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: promptIfNeeded] as CFDictionary
        let trusted = AXIsProcessTrustedWithOptions(options)
        return PermissionStatusDTO(
            accessibility_trusted: trusted,
            screen_recording_granted: false,
            microphone_granted: false
        )
    }
}
