import Foundation

public struct RectDTO: Codable, Equatable {
    public let x: Double
    public let y: Double
    public let width: Double
    public let height: Double

    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }
}

public struct UiElementDTO: Codable, Equatable {
    public let id: String
    public let role: String
    public let subrole: String?
    public let title: String?
    public let label: String?
    public let value: String?
    public let identifier: String?
    public let bounds: RectDTO?
    public let enabled: Bool
    public let focused: Bool
    public let actions: [String]
    public let parent_context: String?
    public let selected: Bool?
    public let checked: Bool?
    public let expanded: Bool?
    public let pressed: Bool?

    public init(
        id: String,
        role: String,
        subrole: String?,
        title: String?,
        label: String?,
        value: String?,
        identifier: String?,
        bounds: RectDTO?,
        enabled: Bool,
        focused: Bool,
        actions: [String],
        parent_context: String? = nil,
        selected: Bool? = nil,
        checked: Bool? = nil,
        expanded: Bool? = nil,
        pressed: Bool? = nil
    ) {
        self.id = id
        self.role = role
        self.subrole = subrole
        self.title = title
        self.label = label
        self.value = value
        self.identifier = identifier
        self.bounds = bounds
        self.enabled = enabled
        self.focused = focused
        self.actions = actions
        self.parent_context = parent_context
        self.selected = selected
        self.checked = checked
        self.expanded = expanded
        self.pressed = pressed
    }
}

public struct VisibleWindowDTO: Codable, Equatable {
    public let app_name: String
    public let bundle_id: String
    public let window_title: String

    public init(app_name: String, bundle_id: String, window_title: String) {
        self.app_name = app_name
        self.bundle_id = bundle_id
        self.window_title = window_title
    }
}

public struct UiSnapshotDTO: Codable, Equatable {
    public let timestamp_ms: UInt64
    public let app_name: String
    public let bundle_id: String
    public let pid: Int32
    public let window_title: String?
    public let window_bounds: RectDTO?
    public let elements: [UiElementDTO]
    public let from_notification: Bool
    public let visible_windows: [VisibleWindowDTO]
    public let page_ready_state: String?

    public init(
        timestamp_ms: UInt64,
        app_name: String,
        bundle_id: String,
        pid: Int32,
        window_title: String?,
        window_bounds: RectDTO?,
        elements: [UiElementDTO],
        from_notification: Bool,
        visible_windows: [VisibleWindowDTO] = [],
        page_ready_state: String? = nil
    ) {
        self.timestamp_ms = timestamp_ms
        self.app_name = app_name
        self.bundle_id = bundle_id
        self.pid = pid
        self.window_title = window_title
        self.window_bounds = window_bounds
        self.elements = elements
        self.from_notification = from_notification
        self.visible_windows = visible_windows
        self.page_ready_state = page_ready_state
    }
}

public struct PermissionStatusDTO: Codable, Equatable {
    public let accessibility_trusted: Bool
    public let screen_recording_granted: Bool
    public let microphone_granted: Bool
}

public struct ActionDTO: Codable {
    public let id: String
    public let action: String
    public let target: ActionTargetDTO
    public let params: [String: JSONValue]?
}

public struct ActionTargetDTO: Codable {
    public let kind: String
    public let id: String?
    public let bundle_id: String?
    public let path: [String]?
    public let keys: [String]?
    public let x: Double?
    public let y: Double?
}

public enum JSONValue: Codable, Equatable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case null

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let n = try? container.decode(Double.self) {
            self = .number(n)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else {
            self = .null
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let s): try container.encode(s)
        case .number(let n): try container.encode(n)
        case .bool(let b): try container.encode(b)
        case .null: try container.encodeNil()
        }
    }

    public var stringValue: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    public var numberValue: Double? {
        if case .number(let n) = self { return n }
        if case .string(let s) = self { return Double(s) }
        return nil
    }
}

public struct IpcRequestDTO: Codable {
    public let type: String
    public let id: String
    public let force_refresh: Bool?
    public let action: ActionDTO?
    public let title: String?
    public let detail: String?
    public let delay_ms: UInt64?
    public let status: String?
    public let question: String?
    public let audio_path: String?
    public let include_image: Bool?
    public let target_pid: Int32?
    public let capture_mode: String?
    public let target_window_title: String?
    public let target_window_bounds: [Double]?
    public let crop_rect: [Double]?
    public let request_id: String?
    public let quiet_ms: UInt64?
    public let since_generation: UInt64?
    public let timeout_ms: UInt64?
}

public enum StableId {
    private static func fnv1aHex(_ key: String) -> String {
        var hash: UInt64 = 14695981039346656037
        for byte in key.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 1099511628211
        }
        return String(format: "%016llx", hash)
    }

    /// Generates a deterministic 64-bit FNV-1a hex ID for an accessibility element
    /// using pid, role, identifier/title, and structural path.
    public static func make(
        pid: Int32,
        role: String,
        identifier: String?,
        title: String?,
        path: String
    ) -> String {
        let key = "\(pid)|\(role)|\(identifier ?? "")|\(title ?? "")|\(path)"
        return "ax_" + fnv1aHex(key)
    }

    /// Generates a stable DOM ID from semantic attributes (role, label, parent context, occurrence)
    /// so dropdowns/ads opening elsewhere in the DOM don't renumber existing inputs/buttons.
    public static func makeDom(
        role: String,
        label: String,
        parentContext: String,
        occurrence: Int
    ) -> String {
        let key = "\(role)|\(label.lowercased())|\(parentContext.lowercased())|\(occurrence)"
        return "dom_" + String(fnv1aHex(key).prefix(12))
    }
}

public struct MenuItemDTO: Codable, Equatable {
    public let title: String
    public let path: [String]
    public let enabled: Bool
}
