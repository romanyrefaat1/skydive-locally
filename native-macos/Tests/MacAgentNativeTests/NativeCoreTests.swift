import XCTest
@testable import MacAgentNativeCore

final class NativeCoreTests: XCTestCase {
    func testCaptureSerialGateLimitsActiveCapturesToOne() async {
        actor Counter {
            var active = 0
            var maximum = 0

            func enter() {
                active += 1
                maximum = max(maximum, active)
            }

            func leave() {
                active -= 1
            }
        }

        let gate = CaptureSerialGate()
        let counter = Counter()
        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<8 {
                group.addTask {
                    await gate.acquire()
                    await counter.enter()
                    try? await Task.sleep(nanoseconds: 5_000_000)
                    await counter.leave()
                    await gate.release()
                }
            }
        }
        let maximum = await counter.maximum
        XCTAssertEqual(maximum, 1)
    }

    func testStableIdIsDeterministicAndSensitiveToPath() {
        let a = StableId.make(pid: 100, role: "AXButton", identifier: "save", title: "Save", path: "0.1")
        let b = StableId.make(pid: 100, role: "AXButton", identifier: "save", title: "Save", path: "0.1")
        let c = StableId.make(pid: 100, role: "AXButton", identifier: "save", title: "Save", path: "0.2")
        XCTAssertEqual(a, b)
        XCTAssertNotEqual(a, c)
        XCTAssertTrue(a.hasPrefix("ax_"))
    }

    func testSnapshotJsonRoundTrip() throws {
        let snap = UiSnapshotDTO(
            timestamp_ms: 12345,
            app_name: "TextEdit",
            bundle_id: "com.apple.TextEdit",
            pid: 555,
            window_title: "Untitled",
            window_bounds: RectDTO(x: 0, y: 0, width: 800, height: 600),
            elements: [
                UiElementDTO(
                    id: "ax_001",
                    role: "AXTextArea",
                    subrole: nil,
                    title: "Document",
                    label: nil,
                    value: "Hello",
                    identifier: "body",
                    bounds: nil,
                    enabled: true,
                    focused: true,
                    actions: ["AXConfirm"],
                    selected: true,
                    checked: false,
                    expanded: true,
                    pressed: nil
                )
            ],
            from_notification: true
        )
        let data = try JSONEncoder().encode(snap)
        let decoded = try JSONDecoder().decode(UiSnapshotDTO.self, from: data)
        XCTAssertEqual(snap, decoded)
        XCTAssertEqual(decoded.elements.first?.selected, true)
        XCTAssertEqual(decoded.elements.first?.checked, false)
        XCTAssertEqual(decoded.elements.first?.expanded, true)
    }
}
