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
                let approveButton = alert.buttons.first
                approveButton?.isEnabled = false
                let timer = Timer(timeInterval: Double(delayMs) / 1000.0, repeats: false) { _ in
                    approveButton?.isEnabled = true
                }
                RunLoop.main.add(timer, forMode: .common)
            }

            let response = alert.runModal()
            approved = (response == .alertFirstButtonReturn)
            sem.signal()
        }

        _ = sem.wait(timeout: .now() + 60.0)
        return approved
    }
}
