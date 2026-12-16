import AppKit
import Foundation

public struct AppEntry: Codable, Equatable {
    public let name: String
    public let bundle_id: String
    public let path: String
}

/// Deterministic in-memory index of installed macOS applications.
/// Avoids LLM guesswork on bundle IDs and resolves app names in < 1 ms after initial scan.
public final class AppIndex {
    private var entries: [AppEntry] = []
    private let lock = NSLock()

    public init() {
        refresh()
    }

    public func refresh() {
        let fm = FileManager.default
        let searchDirs = [
            "/Applications",
            "/System/Applications",
            "/System/Applications/Utilities",
            (NSHomeDirectory() as NSString).appendingPathComponent("Applications"),
        ]

        var found: [AppEntry] = []
        var seenBundles = Set<String>()

        for dir in searchDirs {
            guard let items = try? fm.contentsOfDirectory(atPath: dir) else { continue }
            for item in items where item.hasSuffix(".app") {
                let fullPath = (dir as NSString).appendingPathComponent(item)
                if let bundle = Bundle(path: fullPath),
                   let bundleId = bundle.bundleIdentifier,
                   !seenBundles.contains(bundleId) {
                    seenBundles.insert(bundleId)
                    let displayName = (item as NSString).deletingPathExtension
                    found.append(AppEntry(name: displayName, bundle_id: bundleId, path: fullPath))
                }
            }
        }

        // Also query Spotlight (mdfind) to catch nested apps, PWAs, Setapp, and Homebrew Casks.
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/mdfind")
        proc.arguments = ["kMDItemContentType == 'com.apple.application-bundle'"]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = FileHandle.nullDevice
        if (try? proc.run()) != nil {
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            if let output = String(data: data, encoding: .utf8) {
                for rawPath in output.split(separator: "\n") {
                    let fullPath = String(rawPath).trimmingCharacters(in: .whitespacesAndNewlines)
                    guard fullPath.hasSuffix(".app"),
                          !fullPath.contains("/Trash/"),
                          !fullPath.contains("/.Trash/") else { continue }
                    if let bundle = Bundle(path: fullPath),
                       let bundleId = bundle.bundleIdentifier,
                       !seenBundles.contains(bundleId) {
                        seenBundles.insert(bundleId)
                        let displayName = ((fullPath as NSString).lastPathComponent as NSString).deletingPathExtension
                        found.append(AppEntry(name: displayName, bundle_id: bundleId, path: fullPath))
                    }
                }
            }
        }

        lock.lock()
        entries = found.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
        lock.unlock()
    }

    public func list() -> [AppEntry] {
        lock.lock()
        defer { lock.unlock() }
        return entries
    }

    /// Resolves either an exact bundle_id or a case-insensitive app name/substring.
    public func resolve(_ query: String) -> AppEntry? {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if q.isEmpty { return nil }
        let lower = q.lowercased()

        lock.lock()
        let snapshot = entries
        lock.unlock()

        // 1. Exact bundle_id match
        if let exactBundle = snapshot.first(where: { $0.bundle_id.lowercased() == lower }) {
            return exactBundle
        }
        // 2. Exact app name match
        if let exactName = snapshot.first(where: { $0.name.lowercased() == lower }) {
            return exactName
        }
        // 3. Prefix or substring match (preferring shorter/closer names)
        return snapshot
            .filter { $0.name.lowercased().contains(lower) || $0.bundle_id.lowercased().contains(lower) }
            .min(by: { $0.name.count < $1.name.count })
    }
}
