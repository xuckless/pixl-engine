import Foundation
import Metal
import PixlC

/// A refusal or a failure, in the engine's own words.
public struct PixlError: Error, CustomStringConvertible {
    /// The `PixlError` variant: `InvalidRequest`, `Cancelled` and so on.
    public let code: String
    public let message: String
    /// The variant with its fields: `detail["InvalidRequest"]["field"]`.
    public let detail: [String: Any]

    public var description: String { "\(code): \(message)" }

    /// The request field an `InvalidRequest` names.
    public var field: String? {
        (detail["InvalidRequest"] as? [String: Any])?["field"] as? String
    }
}

/// One thing that is not JSON: a file's bytes, samples, a graph, a font, a
/// model, a GPU session, a cache. Its memory goes when the last reference and
/// the last call using it do. Any number of threads may use it.
public final class PixlObject: @unchecked Sendable {
    let raw: OpaquePointer

    init(_ raw: OpaquePointer) { self.raw = raw }
    deinit { pixl_object_free(raw) }

    /// A file, or raw samples; copied.
    public convenience init(_ data: Data) {
        self.init(data.withUnsafeBytes { b in
            pixl_object_from_bytes(b.bindMemory(to: UInt8.self).baseAddress, b.count)!
        })
    }

    /// A sound's samples; copied.
    public convenience init(_ samples: [Float]) {
        self.init(samples.withUnsafeBufferPointer { pixl_object_from_floats($0.baseAddress, $0.count)! })
    }

    /// A copy of the bytes of a bytes object; `nil` for another kind.
    public var data: Data? {
        var count = 0
        guard let p = pixl_object_bytes(raw, &count) else { return nil }
        return Data(bytes: p, count: count)
    }

    /// The samples of a floats object, readable inside `body` without a copy;
    /// `nil` for another kind.
    public func withFloats<R>(_ body: (UnsafeBufferPointer<Float>) throws -> R) rethrows -> R? {
        var count = 0
        guard let p = pixl_object_floats(raw, &count) else { return nil }
        return try withExtendedLifetime(self) {
            try body(UnsafeBufferPointer(start: p, count: count))
        }
    }

    /// Asks the calls holding this cancel token to stop. `false` for another
    /// kind of object.
    @discardableResult
    public func cancel() -> Bool { pixl_cancel(raw) }

    /// The steps those calls have counted.
    public var progress: (done: UInt64, total: UInt64)? {
        var done: UInt64 = 0
        var total: UInt64 = 0
        return pixl_progress(raw, &done, &total) ? (done, total) : nil
    }

    /// The device of a GPU session, to make textures on; `nil` for another
    /// kind of object.
    public var metalDevice: MTLDevice? {
        guard let device = pixl_gpu_metal_device(raw) else { return nil }
        return Unmanaged<AnyObject>.fromOpaque(device).takeUnretainedValue() as? MTLDevice
    }
}

/// What a call made: its report, and objects under the names the next call
/// takes.
public struct PixlReply {
    public let report: Any
    public let objects: [String: PixlObject]
}

public enum Pixl {
    /// Makes one of the engine's calls (docs/engine/bindings.md) on this
    /// thread, to its end. `request` is JSON: dictionaries, arrays, strings,
    /// numbers and `NSNull`.
    public static func call(
        _ name: String,
        _ request: [String: Any],
        _ objects: [String: PixlObject] = [:]
    ) throws -> PixlReply {
        // `data` raises an Objective-C exception, which Swift cannot catch,
        // for a NaN, an infinity or a value that is not JSON.
        guard JSONSerialization.isValidJSONObject(request) else {
            throw PixlError(
                code: "InvalidRequest",
                message: "request: is not JSON",
                detail: ["InvalidRequest": ["field": "request", "detail": "is not JSON"]]
            )
        }
        let json = try JSONSerialization.data(withJSONObject: request)
        let names = objects.map { (strdup($0.key), $0.value) }
        defer { names.forEach { free($0.0) } }
        let named = names.map { PixlNamed(name: UnsafePointer($0.0), object: $0.1.raw) }
        let reply = withExtendedLifetime(objects) {
            json.withUnsafeBytes { body in
                pixl_call(name, body.bindMemory(to: UInt8.self).baseAddress, body.count, named, named.count)
            }
        }
        return try open(reply!)
    }

    /// `call` on a background queue. A call that takes a `cancel` object is
    /// given one, and cancelling the task cancels it: it then throws once the
    /// engine has stopped. Any other call runs to its end.
    public static func cancellable(
        _ name: String,
        _ request: [String: Any],
        _ objects: [String: PixlObject] = [:]
    ) async throws -> PixlReply {
        var all = objects
        if all["cancel"] == nil && pixl_call_cancels(name) {
            all["cancel"] = try call("cancel", [:]).objects["cancel"]!
        }
        let token = all["cancel"]
        let work = Work(name: name, request: request, objects: all)
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { done in
                DispatchQueue.global().async {
                    done.resume(with: Result { try call(work.name, work.request, work.objects) })
                }
            }
        } onCancel: {
            token?.cancel()
        }
    }

    /// JSON is only read by the call, on one queue.
    private struct Work: @unchecked Sendable {
        let name: String
        let request: [String: Any]
        let objects: [String: PixlObject]
    }

    /// `texture` (RGBA, half or full floats, private or shared storage, on
    /// `gpu.metalDevice`) as an object: attach it to a render as
    /// `textures/<output>` to draw into it, or make it a frame with
    /// `texture_frame`. Wait for your own work on it first.
    public static func texture(_ texture: MTLTexture, on gpu: PixlObject) throws -> PixlObject {
        let sample: String
        switch texture.pixelFormat {
        case .rgba16Float: sample = "F16"
        case .rgba32Float: sample = "F32"
        default:
            throw PixlError(
                code: "InvalidRequest",
                message: "texture: must be rgba16Float or rgba32Float",
                detail: ["InvalidRequest": ["field": "texture", "detail": "must be rgba16Float or rgba32Float"]]
            )
        }
        let spec = try JSONSerialization.data(withJSONObject: [
            "width": texture.width, "height": texture.height, "sample": sample,
        ])
        let reply = spec.withUnsafeBytes { s in
            pixl_texture_from_metal(
                gpu.raw, Unmanaged.passUnretained(texture as AnyObject).toOpaque(),
                s.bindMemory(to: UInt8.self).baseAddress, s.count)
        }
        return try open(reply!).objects["texture"]!
    }

    private static func open(_ reply: OpaquePointer) throws -> PixlReply {
        defer { pixl_reply_free(reply) }
        var count = 0
        let json = Data(bytes: pixl_reply_json(reply, &count)!, count: count)
        let report = try JSONSerialization.jsonObject(with: json, options: .fragmentsAllowed)
        guard pixl_reply_ok(reply) else {
            let e = report as? [String: Any] ?? [:]
            throw PixlError(
                code: e["code"] as? String ?? "",
                message: e["message"] as? String ?? "",
                detail: e["detail"] as? [String: Any] ?? [:])
        }
        var objects: [String: PixlObject] = [:]
        for i in 0..<pixl_reply_count(reply) {
            let bytes = pixl_reply_name(reply, i, &count)!
            let name = String(decoding: UnsafeBufferPointer(start: bytes, count: count), as: UTF8.self)
            objects[name] = PixlObject(pixl_reply_object(reply, i)!)
        }
        return PixlReply(report: report, objects: objects)
    }
}
