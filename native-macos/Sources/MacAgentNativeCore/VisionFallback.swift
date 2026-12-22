import AppKit
import CoreGraphics
import Foundation
import ScreenCaptureKit
import Vision

public struct OcrElementDTO: Codable {
    public let text: String
    public let x: Double
    public let y: Double
    public let width: Double
    public let height: Double
}

public struct VisionCaptureResult: Codable {
    public let ocr_elements: [OcrElementDTO]
    public let image_base64: String?
    public let window_x: Double
    public let window_y: Double
    public let window_width: Double
    public let window_height: Double
    public let image_pixel_width: Double
    public let image_pixel_height: Double
}

/// Phase 4 Vision + Set-of-Mark grounding:
/// Captures the frontmost window via ScreenCaptureKit, runs Apple Vision OCR + Rectangle detection
/// on the Neural Engine, and optionally renders numbered [N] Set-of-Mark badges onto JPEG base64
/// for VLM escalation.
public final class VisionFallback {
    private let timingLock = NSLock()
    private var requestTimings: [String: [TimingLogger.TimingMeasurement]] = [:]

    public init() {}

    public func captureFrontmostWindow(
        requestID: String,
        includeImage: Bool = false,
        targetPID: Int32? = nil,
        captureMode: String = "focused_app",
        targetWindowTitle: String? = nil,
        targetWindowBounds: [Double]? = nil,
        cropRect: [Double]? = nil
    ) async throws -> VisionCaptureResult {
        let timing = startTiming(
            "vision.capture_frontmost_window",
            requestID: requestID,
            details: ["request_id": requestID, "include_image": includeImage]
        )
        var succeeded = false
        defer {
            timing.finish(phase: succeeded ? "success" : (Task.isCancelled ? "timeout" : "error"))
            removeTimings(requestID: requestID)
        }
        if !CGPreflightScreenCaptureAccess() {
            throw NSError(domain: "VisionFallback", code: 3, userInfo: [NSLocalizedDescriptionKey: "Screen Recording permission not granted"])
        }
        let targetApp: NSRunningApplication?
        if let targetPID {
            targetApp = NSRunningApplication(processIdentifier: targetPID)
        } else {
            targetApp = NSWorkspace.shared.frontmostApplication
        }
        let normalizedMode = captureMode.lowercased()
        let isFullScreenCapture = normalizedMode == "full_screen" || normalizedMode == "fullscreen"
        let frontmostApp = NSWorkspace.shared.frontmostApplication

        // The agent observes the frontmost app. Prefer the live frontmost process because
        // the PID cached in an AX snapshot can become stale between observation and capture.
        // Retain the snapshot PID as a fallback when the frontmost app exposes no window.
        var candidateApps: [NSRunningApplication] = []
        // A region is expressed in the AX snapshot's window coordinate space. In that
        // case, prefer the snapshot process so the requested crop cannot be applied to
        // an unrelated foreground window. Ordinary focused-app captures prefer live focus.
        let preferSnapshotWindow = cropRect != nil || targetWindowBounds != nil
        let orderedApps = preferSnapshotWindow
            ? [requestedApp, frontmostApp].compactMap { $0 }
            : [frontmostApp, requestedApp].compactMap { $0 }
        for candidate in orderedApps where
            !candidateApps.contains(where: { $0.processIdentifier == candidate.processIdentifier }) {
            candidateApps.append(candidate)
        }
        guard !candidateApps.isEmpty || isFullScreenCapture else {
            throw NSError(
                domain: "VisionFallback",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "No target or frontmost application is running"]
            )
        }

        var targetApp: NSRunningApplication?
        var appWindows: [SCWindow] = []
        var availableDisplays: [SCDisplay] = []
        var enumerationAttempts = 0
        do {
            let stageTiming = startTiming(
                "vision.enumerate_shareable_content",
                requestID: requestID,
                details: ["request_id": requestID]
            )
            do {
                for attempt in 0..<3 {
                    enumerationAttempts = attempt + 1
                    let content = try await withTaskCancellationHandler {
                        try await SCShareableContent.excludingDesktopWindows(
                            false,
                            onScreenWindowsOnly: true
                        )
                    } onCancel: {
                        stageTiming.finish(
                            phase: "timeout",
                            details: ["request_id": requestID]
                        )
                    }
                    try Task.checkCancellation()
                    availableDisplays = content.displays

                    for candidate in candidateApps {
                        let windows = content.windows.filter {
                            $0.owningApplication?.processID == candidate.processIdentifier
                                && $0.frame.width > 50
                                && $0.frame.height > 50
                        }
                        if !windows.isEmpty {
                            targetApp = candidate
                            appWindows = windows
                            break
                        }
                    }

                    if targetApp != nil || (isFullScreenCapture && !availableDisplays.isEmpty) || attempt == 2 {
                        break
                    }
                    try await Task.sleep(nanoseconds: 150_000_000)
                }
                var enumerationDetails: [String: Any] = [
                    "request_id": requestID,
                    "attempts": enumerationAttempts,
                    "matching_windows": appWindows.count,
                ]
                if let targetApp {
                    enumerationDetails["matched_pid"] = targetApp.processIdentifier
                    enumerationDetails["matched_app"] = targetApp.localizedName ?? "app"
                    stageTiming.finish(phase: "success", details: enumerationDetails)
                } else if isFullScreenCapture && !availableDisplays.isEmpty {
                    enumerationDetails["matched_app"] = "display-only"
                    stageTiming.finish(phase: "success", details: enumerationDetails)
                } else {
                    stageTiming.finish(
                        phase: "error",
                        details: enumerationDetails.merging(
                            ["error": "No visible window for frontmost app"]
                        ) { _, new in new }
                    )
                }
            } catch {
                stageTiming.finish(
                    phase: Task.isCancelled ? "timeout" : "error",
                    details: ["error": error.localizedDescription]
                )
                throw error
            }
        }

        let requestedFrame: CGRect? = targetWindowBounds.flatMap { values in
            guard values.count == 4,
                  values.allSatisfy({ $0.isFinite }),
                  values[2] > 0,
                  values[3] > 0
            else { return nil }
            return CGRect(
                x: CGFloat(values[0]),
                y: CGFloat(values[1]),
                width: CGFloat(values[2]),
                height: CGFloat(values[3])
            )
        }
        let exactTitleMatch = targetWindowTitle
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .flatMap { requestedTitle in
                appWindows.first(where: {
                    ($0.title ?? "").trimmingCharacters(in: .whitespacesAndNewlines) == requestedTitle
                })
            }
        let geometryMatch: SCWindow? = requestedFrame.flatMap { frame in
            let score: (SCWindow) -> CGFloat = { window in
                let candidate = window.frame
                let intersection = candidate.intersection(frame)
                let intersectionArea = intersection.isNull ? 0 : intersection.width * intersection.height
                let unionArea = candidate.width * candidate.height + frame.width * frame.height - intersectionArea
                let iouPenalty = unionArea > 0 ? 1 - intersectionArea / unionArea : 1
                let scale = max(max(frame.width, frame.height), 1)
                let centerPenalty = hypot(candidate.midX - frame.midX, candidate.midY - frame.midY) / scale
                let sizePenalty = abs(candidate.width - frame.width) / max(frame.width, 1)
                    + abs(candidate.height - frame.height) / max(frame.height, 1)
                return iouPenalty + centerPenalty * 0.25 + sizePenalty * 0.1
            }
            return appWindows.min(by: { score($0) < score($1) })
        }
        let targetWin = geometryMatch
            ?? exactTitleMatch
            ?? appWindows.max(by: {
                ($0.frame.width * $0.frame.height) < ($1.frame.width * $1.frame.height)
            })
        if !isFullScreenCapture && (targetApp == nil || targetWin == nil) {
            let requestedName = requestedApp?.localizedName ?? "requested app"
            let frontmostName = frontmostApp?.localizedName ?? "frontmost app"
            throw NSError(
                domain: "VisionFallback",
                code: 2,
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "No visible window found for \(requestedName) or fallback \(frontmostName)"
                ]
            )
        }

        let captureFrame: CGRect
        let filter: SCContentFilter
        if isFullScreenCapture {
            let anchorFrame = targetWin?.frame ?? NSScreen.main?.frame
            let anchorCenter = anchorFrame.map {
                CGPoint(x: $0.midX, y: $0.midY)
            }
            let display = anchorCenter.flatMap { center in
                availableDisplays.first(where: { $0.frame.contains(center) })
            } ?? availableDisplays.first
            guard let display else {
                throw NSError(
                    domain: "VisionFallback",
                    code: 6,
                    userInfo: [NSLocalizedDescriptionKey: "ScreenCaptureKit did not expose a display for full-screen capture"]
                )
            }
            filter = SCContentFilter(display: display, excludingWindows: [])
            captureFrame = display.frame
        } else {
            guard let targetWin else {
                throw NSError(
                    domain: "VisionFallback",
                    code: 2,
                    userInfo: [NSLocalizedDescriptionKey: "No visible target window is available for focused-app capture"]
                )
            }
            filter = SCContentFilter(desktopIndependentWindow: targetWin)
            captureFrame = targetWin.frame
        }

        let captureLegacyImage: () async throws -> CGImage = {
            let configuration = SCStreamConfiguration()
            configuration.width = max(1, Int(captureFrame.width))
            configuration.height = max(1, Int(captureFrame.height))
            configuration.showsCursor = false
            return try await SCScreenshotManager.captureImage(
                contentFilter: filter,
                configuration: configuration
            )
        }

        let requestedRegionFrame: CGRect? = cropRect.flatMap { rect in
            guard rect.count == 4,
                  rect.allSatisfy({ $0.isFinite && (0.0...1000.0).contains($0) }),
                  rect[2] > rect[0],
                  rect[3] > rect[1]
            else { return nil }
            return CGRect(
                x: captureFrame.origin.x + CGFloat(rect[0] / 1000.0) * captureFrame.width,
                y: captureFrame.origin.y + CGFloat(rect[1] / 1000.0) * captureFrame.height,
                width: CGFloat((rect[2] - rect[0]) / 1000.0) * captureFrame.width,
                height: CGFloat((rect[3] - rect[1]) / 1000.0) * captureFrame.height
            )
        }

        let cgImage: CGImage
        var lastCaptureError: Error?
        var captured: CGImage?
        var capturedFrame = captureFrame
        var capturedAtRequestedRegion = false
        for attempt in 0..<2 {
            try Task.checkCancellation()
            do {
                if #available(macOS 26.0, *), attempt == 0 {
                    let stageTiming = startTiming(
                        "vision.capture_screenshot",
                        requestID: requestID,
                        details: [
                            "request_id": requestID,
                            "window_id": targetWin?.windowID ?? 0,
                            "window_width": captureFrame.width,
                            "window_height": captureFrame.height,
                            "attempt": attempt + 1,
                        ]
                    )
                    do {
                        let configuration = SCScreenshotConfiguration()
                        configuration.showsCursor = false
                        configuration.ignoreShadows = true
                        configuration.displayIntent = .local
                        configuration.dynamicRange = .sdr
                        let output = try await withTaskCancellationHandler {
                            if let requestedRegionFrame {
                                // This API samples only the requested screen rectangle,
                                // avoiding a full-window/display image for small checks.
                                return try await SCScreenshotManager.captureScreenshot(
                                    rect: requestedRegionFrame,
                                    configuration: configuration
                                )
                            }
                            return try await SCScreenshotManager.captureScreenshot(
                                contentFilter: filter,
                                configuration: configuration
                            )
                        } onCancel: {
                            stageTiming.finish(
                                phase: "timeout",
                                details: ["request_id": requestID]
                            )
                        }
                        try Task.checkCancellation()
                        guard let image = output.sdrImage else {
                            throw NSError(
                                domain: "VisionFallback",
                                code: 4,
                                userInfo: [NSLocalizedDescriptionKey: "ScreenCaptureKit returned no SDR screenshot"]
                            )
                        }
                        stageTiming.finish(phase: "success", details: ["request_id": requestID])
                        captured = image
                        if let requestedRegionFrame {
                            capturedFrame = requestedRegionFrame
                            capturedAtRequestedRegion = true
                        }
                    } catch {
                        stageTiming.finish(
                            phase: Task.isCancelled ? "timeout" : "error",
                            details: ["error": error.localizedDescription]
                        )
                        throw error
                    }
                } else {
                    let stageTiming = TimingLogger.start(
                        "vision.capture_image_legacy",
                        details: [
                            "request_id": requestID,
                            "window_id": targetWin?.windowID ?? 0,
                            "window_width": captureFrame.width,
                            "window_height": captureFrame.height,
                            "attempt": attempt + 1,
                        ]
                    )
                    do {
                        let image = try await withTaskCancellationHandler {
                            try await captureLegacyImage()
                        } onCancel: {
                            stageTiming.finish(
                                phase: "timeout",
                                details: ["request_id": requestID]
                            )
                        }
                        try Task.checkCancellation()
                        stageTiming.finish(phase: "success")
                        captured = image
                    } catch {
                        stageTiming.finish(
                            phase: Task.isCancelled ? "timeout" : "error",
                            details: ["error": error.localizedDescription]
                        )
                        throw error
                    }
                }
                break
            } catch {
                lastCaptureError = error
                if Task.isCancelled || attempt == 1 {
                    break
                }
                try? await Task.sleep(nanoseconds: 150_000_000)
            }
        }
        guard let captured else {
            throw lastCaptureError ?? NSError(
                domain: "VisionFallback",
                code: 5,
                userInfo: [NSLocalizedDescriptionKey: "ScreenCaptureKit failed to capture window"]
            )
        }
        cgImage = captured

        // A macOS 26 region capture is already cropped at the ScreenCaptureKit source.
        // On older systems, retain a safe in-process crop of the full focused-app image.
        // In both cases, returned geometry describes exactly the image sent to the model.
        let outputImage: CGImage
        let outputFrame: CGRect
        if capturedAtRequestedRegion {
            outputImage = cgImage
            outputFrame = capturedFrame
        } else if let cropRect,
           cropRect.count == 4,
           cropRect.allSatisfy({ $0.isFinite && (0.0...1000.0).contains($0) }),
           cropRect[2] > cropRect[0],
           cropRect[3] > cropRect[1]
        {
            let imgW = Double(cgImage.width)
            let imgH = Double(cgImage.height)
            let px1 = max(0, min(imgW - 1, (cropRect[0] / 1000.0) * imgW))
            let py1 = max(0, min(imgH - 1, (cropRect[1] / 1000.0) * imgH))
            let px2 = max(px1 + 1, min(imgW, (cropRect[2] / 1000.0) * imgW))
            let py2 = max(py1 + 1, min(imgH, (cropRect[3] / 1000.0) * imgH))
            let pixelRect = CGRect(x: px1, y: py1, width: px2 - px1, height: py2 - py1)
            guard let cropped = cgImage.cropping(to: pixelRect) else {
                throw NSError(
                    domain: "VisionFallback",
                    code: 7,
                    userInfo: [NSLocalizedDescriptionKey: "Could not crop the requested screenshot region"]
                )
            }
            outputImage = cropped
            outputFrame = CGRect(
                x: captureFrame.origin.x + CGFloat(cropRect[0] / 1000.0) * captureFrame.width,
                y: captureFrame.origin.y + CGFloat(cropRect[1] / 1000.0) * captureFrame.height,
                width: CGFloat((cropRect[2] - cropRect[0]) / 1000.0) * captureFrame.width,
                height: CGFloat((cropRect[3] - cropRect[1]) / 1000.0) * captureFrame.height
            )
        } else {
            outputImage = cgImage
            outputFrame = captureFrame
        }

        let elements = try detectTextAndBoxes(
            in: outputImage,
            windowFrame: outputFrame,
            requestID: requestID,
            detectRectangles: true
        )

        var b64: String? = nil
        if includeImage {
            let overlayTiming = startTiming(
                "vision.render_set_of_marks",
                requestID: requestID,
                details: ["request_id": requestID, "element_count": elements.count]
            )
            let annotated = drawSetOfMarkOverlay(
                cgImage: outputImage,
                elements: elements,
                windowFrame: outputFrame
            ) ?? outputImage
            overlayTiming.finish(phase: "success")
            let encodeTiming = startTiming(
                "vision.encode_jpeg",
                requestID: requestID,
                details: [
                    "request_id": requestID,
                    "max_width": 896,
                    "cropped": cropRect != nil,
                ]
            )
            b64 = encodeJpegBase64(annotated, maxWidth: 896, quality: 0.55)
            encodeTiming.finish(
                phase: b64 == nil ? "error" : "success",
                details: ["encoded": b64 != nil]
            )
        }

        succeeded = true
        return VisionCaptureResult(
            ocr_elements: elements,
            image_base64: b64,
            window_x: Double(outputFrame.origin.x),
            window_y: Double(outputFrame.origin.y),
            window_width: Double(outputFrame.width),
            window_height: Double(outputFrame.height),
            image_pixel_width: Double(outputImage.width),
            image_pixel_height: Double(outputImage.height)
        )
    }

    public func cancelCapture(requestID: String) {
        timingLock.lock()
        let timings = requestTimings[requestID] ?? []
        timingLock.unlock()
        for timing in timings {
            timing.finish(phase: "timeout", details: ["request_id": requestID])
        }
    }

    private func startTiming(
        _ operation: String,
        requestID: String,
        details: [String: Any]
    ) -> TimingLogger.TimingMeasurement {
        let timing = TimingLogger.start(operation, details: details)
        timingLock.lock()
        requestTimings[requestID, default: []].append(timing)
        timingLock.unlock()
        return timing
    }

    private func removeTimings(requestID: String) {
        timingLock.lock()
        requestTimings.removeValue(forKey: requestID)
        timingLock.unlock()
    }

    private func detectTextAndBoxes(
        in image: CGImage,
        windowFrame: CGRect,
        requestID: String,
        detectRectangles: Bool = true
    ) throws -> [OcrElementDTO] {
        let textReq = VNRecognizeTextRequest()
        textReq.recognitionLevel = .accurate
        textReq.usesLanguageCorrection = false

        let rectReq = VNDetectRectanglesRequest()
        rectReq.maximumObservations = 40
        rectReq.minimumConfidence = 0.55
        rectReq.minimumAspectRatio = 0.2
        rectReq.maximumAspectRatio = 1.0
        rectReq.minimumSize = 0.015

        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        do {
            let timing = startTiming(
                "vision.ocr_and_rectangle_detection",
                requestID: requestID,
                details: [
                    "request_id": requestID,
                    "image_width": image.width,
                    "image_height": image.height,
                ]
            )
            do {
                if detectRectangles {
                    try handler.perform([textReq, rectReq])
                } else {
                    try handler.perform([textReq])
                }
                timing.finish(phase: "success")
            } catch {
                timing.finish(
                    phase: Task.isCancelled ? "timeout" : "error",
                    details: ["error": error.localizedDescription]
                )
                throw error
            }
        }

        var out: [OcrElementDTO] = []
        out.reserveCapacity(70)

        if let textObs = textReq.results {
            for obs in textObs.prefix(55) {
                guard let top = obs.topCandidates(1).first else { continue }
                let text = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
                if text.isEmpty { continue }
                let box = obs.boundingBox
                let x = Double(windowFrame.origin.x) + Double(box.origin.x) * Double(windowFrame.width)
                let y = Double(windowFrame.origin.y) + (1.0 - Double(box.origin.y) - Double(box.height)) * Double(windowFrame.height)
                let w = Double(box.width) * Double(windowFrame.width)
                let h = Double(box.height) * Double(windowFrame.height)
                out.append(OcrElementDTO(text: text, x: x.rounded(), y: y.rounded(), width: w.rounded(), height: h.rounded()))
            }
        }

        // Keep OCR text bounds AND emit enclosing shape borders separately as "[box] <label>"
        if let rectObs = rectReq.results {
            let winW = Double(windowFrame.width)
            let winH = Double(windowFrame.height)
            let rects: [(x: Double, y: Double, w: Double, h: Double, area: Double)] = rectObs.compactMap { obs in
                let box = obs.boundingBox
                let x = Double(windowFrame.origin.x) + Double(box.origin.x) * winW
                let y = Double(windowFrame.origin.y) + (1.0 - Double(box.origin.y) - Double(box.height)) * winH
                let w = Double(box.width) * winW
                let h = Double(box.height) * winH
                // Skip huge outer containers (> 60% of window)
                if w > winW * 0.6 && h > winH * 0.6 { return nil }
                return (x, y, w, h, w * h)
            }

            // Emit the smallest enclosing rectangle alongside each OCR label so both text and border bounds are visible
            let ocrCount = out.count
            var usedRects = Set<Int>()
            for i in 0..<ocrCount {
                if out.count >= 70 { break }
                let el = out[i]
                let elCx = el.x + el.width / 2.0
                let elCy = el.y + el.height / 2.0
                let elArea = max(el.width * el.height, 1.0)
                var bestIdx: Int? = nil
                var bestArea = Double.greatestFiniteMagnitude
                for (ri, r) in rects.enumerated() {
                    guard r.w <= winW * 0.35 && r.h <= winH * 0.25 else { continue }
                    guard elCx >= r.x && elCx <= (r.x + r.w) && elCy >= r.y && elCy <= (r.y + r.h) else { continue }
                    guard r.area >= elArea && elArea >= r.area * 0.05 else { continue }
                    if r.area < bestArea {
                        bestArea = r.area
                        bestIdx = ri
                    }
                }
                if let bi = bestIdx, !usedRects.contains(bi) {
                    let r = rects[bi]
                    out.append(OcrElementDTO(
                        text: "[box] \(el.text)",
                        x: r.x.rounded(),
                        y: r.y.rounded(),
                        width: r.w.rounded(),
                        height: r.h.rounded()
                    ))
                    usedRects.insert(bi)
                }
            }

            for (ri, r) in rects.enumerated() {
                if out.count >= 70 { break }
                if usedRects.contains(ri) { continue }
                let cx = r.x + r.w / 2.0
                let cy = r.y + r.h / 2.0
                let overlapsOcr = out.prefix(ocrCount).contains { el in
                    cx >= el.x && cx <= (el.x + el.width) && cy >= el.y && cy <= (el.y + el.height)
                }
                if !overlapsOcr {
                    out.append(OcrElementDTO(text: "[box]", x: r.x.rounded(), y: r.y.rounded(), width: r.w.rounded(), height: r.h.rounded()))
                }
            }
        }
        return out
    }

    private func drawSetOfMarkOverlay(cgImage: CGImage, elements: [OcrElementDTO], windowFrame: CGRect) -> CGImage? {
        let width = cgImage.width
        let height = cgImage.height
        guard let colorSpace = cgImage.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                  data: nil,
                  width: width,
                  height: height,
                  bitsPerComponent: 8,
                  bytesPerRow: 0,
                  space: colorSpace,
                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
              ) else {
            return nil
        }

        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        let scaleX = CGFloat(width) / max(windowFrame.width, 1)
        let scaleY = CGFloat(height) / max(windowFrame.height, 1)

        let font = NSFont.boldSystemFont(ofSize: 12 * scaleX)
        let attrs: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: NSColor.white,
        ]

        NSGraphicsContext.saveGraphicsState()
        let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.current = nsCtx

        for (idx, el) in elements.prefix(60).enumerated() {
            let num = idx + 1
            let rx = CGFloat(el.x - Double(windowFrame.origin.x)) * scaleX
            let rw = CGFloat(el.width) * scaleX
            let rh = CGFloat(el.height) * scaleY
            // CoreGraphics origin is bottom-left
            let ry = CGFloat(height) - (CGFloat(el.y - Double(windowFrame.origin.y)) * scaleY) - rh

            ctx.setStrokeColor(NSColor.systemRed.cgColor)
            ctx.setLineWidth(1.5 * scaleX)
            ctx.stroke(CGRect(x: rx, y: ry, width: rw, height: rh))

            let badge = "[\(num)]" as NSString
            let size = badge.size(withAttributes: attrs)
            let bx = max(0, rx)
            let by = min(CGFloat(height) - size.height - 2, ry + rh)
            ctx.setFillColor(NSColor.systemRed.withAlphaComponent(0.88).cgColor)
            ctx.fill(CGRect(x: bx, y: by, width: size.width + 4, height: size.height + 2))
            badge.draw(at: CGPoint(x: bx + 2, y: by + 1), withAttributes: attrs)
        }

        NSGraphicsContext.restoreGraphicsState()
        return ctx.makeImage()
    }

    private func encodeJpegBase64(_ image: CGImage, maxWidth: Int, quality: CGFloat) -> String? {
        let targetImage: CGImage
        if image.width > maxWidth, maxWidth > 0, let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) {
            let scale = CGFloat(maxWidth) / CGFloat(image.width)
            let newWidth = maxWidth
            let newHeight = max(1, Int((CGFloat(image.height) * scale).rounded()))
            if let ctx = CGContext(
                data: nil,
                width: newWidth,
                height: newHeight,
                bitsPerComponent: 8,
                bytesPerRow: 0,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) {
                ctx.interpolationQuality = .medium
                ctx.draw(image, in: CGRect(x: 0, y: 0, width: newWidth, height: newHeight))
                targetImage = ctx.makeImage() ?? image
            } else {
                targetImage = image
            }
        } else {
            targetImage = image
        }
        let rep = NSBitmapImageRep(cgImage: targetImage)
        guard let data = rep.representation(using: .jpeg, properties: [.compressionFactor: quality]) else {
            return nil
        }
        return data.base64EncodedString()
    }
}
