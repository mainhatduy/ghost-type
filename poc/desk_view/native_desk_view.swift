import AVFoundation
import CoreImage
import CoreMedia
import CoreVideo
import Foundation

// Ensure broken stdout pipes return EPIPE instead of terminating abruptly.
signal(SIGPIPE, SIG_IGN)

private func writeStderr(_ message: String) {
    let line = message.hasSuffix("\n") ? message : "\(message)\n"
    if let data = line.data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private func writeAll(fd: Int32, pointer: UnsafeRawPointer, count: Int) -> Bool {
    var written = 0
    while written < count {
        let result = Darwin.write(fd, pointer.advanced(by: written), count - written)
        if result > 0 {
            written += result
        } else if result == -1 && errno == EINTR {
            continue
        } else {
            return false
        }
    }
    return true
}

private func discoverDeskViewDevices() -> [AVCaptureDevice] {
    var seen = Set<String>()
    var results: [AVCaptureDevice] = []

    func addDevice(_ device: AVCaptureDevice?) {
        guard let device = device else { return }
        if seen.insert(device.uniqueID).inserted {
            results.append(device)
        }
    }

    let deskSession = AVCaptureDevice.DiscoverySession(
        deviceTypes: [.deskViewCamera],
        mediaType: .video,
        position: .unspecified
    )
    for device in deskSession.devices {
        addDevice(device)
    }

    let companionParents = AVCaptureDevice.DiscoverySession(
        deviceTypes: [.builtInWideAngleCamera, .continuityCamera],
        mediaType: .video,
        position: .unspecified
    )
    for device in companionParents.devices {
        addDevice(device.companionDeskViewCamera)
    }

    return results
}

private func ensureCameraPermission() -> Bool {
    let status = AVCaptureDevice.authorizationStatus(for: .video)
    switch status {
    case .authorized:
        return true
    case .notDetermined:
        let semaphore = DispatchSemaphore(value: 0)
        var granted = false
        AVCaptureDevice.requestAccess(for: .video) { ok in
            granted = ok
            semaphore.signal()
        }
        semaphore.wait()
        return granted
    case .denied:
        writeStderr("Camera permission denied. Grant camera access to your terminal in System Settings > Privacy & Security > Camera.")
        return false
    case .restricted:
        writeStderr("Camera access is restricted on this Mac.")
        return false
    @unknown default:
        writeStderr("Unknown camera authorization status.")
        return false
    }
}

private func configureFrameRate(device: AVCaptureDevice, targetFPS: Int) {
    let fps = max(1, min(targetFPS, 120))
    let desired = CMTime(value: 1, timescale: CMTimeScale(fps))

    var selectedRange: AVFrameRateRange?
    for range in device.activeFormat.videoSupportedFrameRateRanges {
        if Double(fps) >= range.minFrameRate && Double(fps) <= range.maxFrameRate {
            selectedRange = range
            break
        }
    }
    guard selectedRange != nil else { return }

    do {
        try device.lockForConfiguration()
        device.activeVideoMinFrameDuration = desired
        device.activeVideoMaxFrameDuration = desired
        device.unlockForConfiguration()
    } catch {
        // Non-fatal: continue with the camera's default frame rate.
    }
}

private final class FrameStreamer: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let colorSpace = CGColorSpaceCreateDeviceRGB()
    private let jpegOptions: [CIImageRepresentationOption: Any]
    private let stdoutFD = STDOUT_FILENO
    private let onPipeError: () -> Void
    private var stopped = false

    init(quality: Float, onPipeError: @escaping () -> Void) {
        let clamped = max(0.1, min(quality, 1.0))
        self.jpegOptions = [
            CIImageRepresentationOption(
                rawValue: kCGImageDestinationLossyCompressionQuality as String
            ): clamped
        ]
        self.onPipeError = onPipeError
        super.init()
    }

    func markStopped() {
        stopped = true
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        if stopped {
            return
        }
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }

        let image = CIImage(cvPixelBuffer: pixelBuffer)
        guard let jpegData = ciContext.jpegRepresentation(
            of: image,
            colorSpace: colorSpace,
            options: jpegOptions
        ) else {
            return
        }

        guard jpegData.count <= Int(UInt32.max) else {
            return
        }

        var bigEndianLength = UInt32(jpegData.count).bigEndian
        let headerOk = withUnsafeBytes(of: &bigEndianLength) { rawBuf -> Bool in
            guard let base = rawBuf.baseAddress else { return false }
            return writeAll(fd: stdoutFD, pointer: base, count: rawBuf.count)
        }
        if !headerOk {
            stopped = true
            onPipeError()
            return
        }

        let bodyOk = jpegData.withUnsafeBytes { rawBuf -> Bool in
            guard let base = rawBuf.baseAddress else { return true }
            return writeAll(fd: stdoutFD, pointer: base, count: rawBuf.count)
        }
        if !bodyOk {
            stopped = true
            onPipeError()
        }
    }
}

private enum Mode {
    case list
    case stream(deviceID: String?, fps: Int, quality: Float)
}

private func parseArgs() -> Mode? {
    let args = Array(CommandLine.arguments.dropFirst())
    if args.isEmpty || args.contains("--list") {
        return .list
    }
    guard args.contains("--stream") else {
        writeStderr("Usage: native_desk_view --list | --stream [--device-id <id>] [--fps 60] [--quality 0.72]")
        return nil
    }

    var deviceID: String?
    var fps = 60
    var quality: Float = 0.72

    var idx = 0
    while idx < args.count {
        let arg = args[idx]
        switch arg {
        case "--stream":
            idx += 1
        case "--device-id":
            guard idx + 1 < args.count else {
                writeStderr("Missing value for --device-id")
                return nil
            }
            let val = args[idx + 1]
            deviceID = val.isEmpty ? nil : val
            idx += 2
        case "--fps":
            guard idx + 1 < args.count, let parsed = Int(args[idx + 1]), parsed > 0 else {
                writeStderr("Invalid value for --fps")
                return nil
            }
            fps = parsed
            idx += 2
        case "--quality":
            guard idx + 1 < args.count, let parsed = Float(args[idx + 1]), parsed > 0.0, parsed <= 1.0 else {
                writeStderr("Invalid value for --quality (expected 0.0 < quality <= 1.0)")
                return nil
            }
            quality = parsed
            idx += 2
        default:
            writeStderr("Unknown argument: \(arg)")
            return nil
        }
    }

    return .stream(deviceID: deviceID, fps: fps, quality: quality)
}

private func runList() -> Int32 {
    let devices = discoverDeskViewDevices()
    let payload: [[String: String]] = devices.map { device in
        [
            "id": device.uniqueID,
            "name": device.localizedName,
        ]
    }
    do {
        let json = try JSONSerialization.data(withJSONObject: payload, options: [])
        FileHandle.standardOutput.write(json)
        FileHandle.standardOutput.write(Data([0x0A]))
        return 0
    } catch {
        writeStderr("Failed to encode device list JSON: \(error)")
        return 1
    }
}

private func runStream(deviceID: String?, fps: Int, quality: Float) -> Int32 {
    guard ensureCameraPermission() else {
        return 1
    }

    let devices = discoverDeskViewDevices()
    guard !devices.isEmpty else {
        writeStderr("No Desk View camera found on this Mac.")
        return 1
    }

    let selectedDevice: AVCaptureDevice
    if let requestedID = deviceID, !requestedID.isEmpty {
        guard let matched = devices.first(where: { $0.uniqueID == requestedID }) else {
            writeStderr("Requested Desk View camera not found: \(requestedID)")
            return 1
        }
        selectedDevice = matched
    } else {
        selectedDevice = devices[0]
    }

    let session = AVCaptureSession()
    session.beginConfiguration()

    let input: AVCaptureDeviceInput
    do {
        input = try AVCaptureDeviceInput(device: selectedDevice)
    } catch {
        session.commitConfiguration()
        writeStderr("Failed to open Desk View camera '\(selectedDevice.localizedName)': \(error)")
        return 1
    }
    guard session.canAddInput(input) else {
        session.commitConfiguration()
        writeStderr("Unable to attach Desk View camera input to capture session.")
        return 1
    }
    session.addInput(input)

    let output = AVCaptureVideoDataOutput()
    output.alwaysDiscardsLateVideoFrames = true
    output.videoSettings = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
    ]

    let captureQueue = DispatchQueue(label: "com.ghosttype.deskview.capture", qos: .userInteractive)
    let stopSemaphore = DispatchSemaphore(value: 0)
    var signalSent = false
    let stopLock = NSLock()
    func requestStop() {
        stopLock.lock()
        let shouldSignal = !signalSent
        signalSent = true
        stopLock.unlock()
        if shouldSignal {
            stopSemaphore.signal()
        }
    }

    let streamer = FrameStreamer(quality: quality, onPipeError: requestStop)
    output.setSampleBufferDelegate(streamer, queue: captureQueue)

    guard session.canAddOutput(output) else {
        session.commitConfiguration()
        writeStderr("Unable to attach video data output to capture session.")
        return 1
    }
    session.addOutput(output)

    if session.canSetSessionPreset(.hd1280x720) {
        session.sessionPreset = .hd1280x720
    } else if session.canSetSessionPreset(.high) {
        session.sessionPreset = .high
    }
    session.commitConfiguration()

    configureFrameRate(device: selectedDevice, targetFPS: fps)

    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let sigQueue = DispatchQueue(label: "com.ghosttype.deskview.signals")
    let sigIntSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: sigQueue)
    let sigTermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: sigQueue)
    sigIntSource.setEventHandler(handler: requestStop)
    sigTermSource.setEventHandler(handler: requestStop)
    sigIntSource.resume()
    sigTermSource.resume()

    session.startRunning()
    stopSemaphore.wait()

    streamer.markStopped()
    session.stopRunning()
    sigIntSource.cancel()
    sigTermSource.cancel()
    return 0
}

guard let mode = parseArgs() else {
    exit(1)
}

switch mode {
case .list:
    exit(runList())
case .stream(let deviceID, let fps, let quality):
    exit(runStream(deviceID: deviceID, fps: fps, quality: quality))
}
