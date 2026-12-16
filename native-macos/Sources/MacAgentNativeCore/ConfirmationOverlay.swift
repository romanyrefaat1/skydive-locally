import AppKit
import Foundation

/// Native AppKit confirmation overlay with a mandatory safety delay before approving
/// sensitive or irreversible actions.
public enum ConfirmationOverlay {
    public static func prompt(title: String, detail: String, delayMs: UInt64) -> Bool {
        var approved = false
        let sem = DispatchSemaphore(value: 0)

        DispatchQueue.main.async {
            let alert = NSAlert()
            alert.messageText = title
            alert.informativeText = "\(detail)\n\nSafety delay: \(delayMs) ms before confirmation."
            alert.alertStyle = .warning
            alert.addButton(withTitle: "Approve")
            alert.addButton(withTitle: "Cancel")

            if delayMs > 0 {
                alert.buttons.first?.isEnabled = false
                DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(Int(delayMs))) {
                    alert.buttons.first?.isEnabled = true
                }
            }

            let response = alert.runModal()
            approved = (response == .alertFirstButtonReturn)
            sem.signal()
        }

        _ = sem.wait(timeout: .now() + 60.0)
        return approved
    }
}
