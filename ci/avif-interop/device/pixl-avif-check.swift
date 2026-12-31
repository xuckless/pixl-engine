// pixl-avif-check.swift: what macOS itself makes of the AVIF files PIXL wrote
// (Pass 73). A dev-only tool: it reads files and writes small renders and
// notes, changes nothing, and sends nothing anywhere.
//
// Needs macOS 15 or later. Run in Terminal, from this folder:
//
//     swift pixl-avif-check.swift . results
//
// For every picture here (.avif, .heic, .jpg, .png) it writes results/<name>/:
//   info.json   ImageIO's view: the file type it recognised, its properties
//               (GPS removed), the full decode (size, bits, colour space,
//               alpha, milliseconds), whether it sees a gain map, Core
//               Image's HDR headroom, and every step that failed and why.
//   sdr.png     Core Image's normal (SDR) rendering, 512 pixels on the long
//               side, 16-bit Display P3.
//   hdr.tiff    Core Image's HDR rendering (expandToHDR), 512 pixels, 32-bit
//               float extended linear Rec.2020: values above 1.0 are
//               highlights above SDR white.
// results/manifest.json lists the files and the macOS version.
//
// About 4 MB per picture, 100 MB in all. The 268-megapixel file takes a few
// seconds and about 2 GB of memory to decode.

import CoreImage
import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers

let args = CommandLine.arguments
guard args.count == 3 else {
    print("usage: swift pixl-avif-check.swift <folder> <out folder>")
    exit(2)
}
let inDir = URL(fileURLWithPath: args[1], isDirectory: true)
let outDir = URL(fileURLWithPath: args[2], isDirectory: true)
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

let osVersion = ProcessInfo.processInfo.operatingSystemVersionString
let displayP3 = CGColorSpace(name: CGColorSpace.displayP3)!
let linear2020 = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!
let context = CIContext(options: [
    .workingFormat: CIFormat.RGBAf,
    .cacheIntermediates: false,
])
let longSide: CGFloat = 512

func writeImage(_ image: CGImage, to url: URL, type: UTType) throws {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil)
    else { throw NSError(domain: "pixl", code: 1, userInfo: [NSLocalizedDescriptionKey: "cannot create \(url.lastPathComponent)"]) }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest)
    else { throw NSError(domain: "pixl", code: 2, userInfo: [NSLocalizedDescriptionKey: "cannot write \(url.lastPathComponent)"]) }
}

func plain(_ value: Any) -> Any {
    switch value {
    case let d as [String: Any]: return d.mapValues(plain)
    case let d as NSDictionary:
        var out: [String: Any] = [:]
        for (k, v) in d { out["\(k)"] = plain(v) }
        return out
    case let a as [Any]: return a.map(plain)
    case let n as NSNumber: return n
    case let s as String: return s
    case let data as Data: return "<\(data.count) bytes>"
    default: return "\(value)"
    }
}

func milliseconds(since start: Date) -> Int { Int(Date().timeIntervalSince(start) * 1000) }

// A picture at 512 pixels on its long side, rendered into `space`.
func small(_ image: CIImage) -> CIImage {
    let e = image.extent
    let scale: CGFloat = min(1, longSide / max(e.width, e.height))
    return image.applyingFilter("CILanczosScaleTransform", parameters: [
        kCIInputScaleKey: scale, kCIInputAspectRatioKey: 1.0,
    ])
}

func render(_ image: CIImage, format: CIFormat, space: CGColorSpace) -> CGImage? {
    let s = small(image)
    let e = s.extent
    let rect = CGRect(x: e.origin.x.rounded(.up), y: e.origin.y.rounded(.up),
                      width: e.width.rounded(.down), height: e.height.rounded(.down))
    return context.createCGImage(s, from: rect, format: format, colorSpace: space)
}

let kinds = ["avif", "heic", "jpg", "jpeg", "png"]
let names = try FileManager.default.contentsOfDirectory(atPath: inDir.path)
    .filter { kinds.contains(($0 as NSString).pathExtension.lowercased()) }
    .sorted()
var manifest: [[String: Any]] = []

@available(macOS 15.0, *)
func check(_ name: String) throws -> [String: Any] {
    let src = inDir.appendingPathComponent(name)
    let dir = outDir.appendingPathComponent(name, isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    var info: [String: Any] = ["file": name, "macos": osVersion]
    var failures: [String] = []
    print("== \(name)")
    if let bytes = try? Data(contentsOf: src) {
        info["bytes"] = bytes.count
        info["sha256"] = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    }

    // 1. ImageIO: does it recognise the file, what does it say, can it decode.
    if let source = CGImageSourceCreateWithURL(src as CFURL, nil) {
        info["type"] = (CGImageSourceGetType(source) as String?) ?? "unrecognised"
        info["image_count"] = CGImageSourceGetCount(source)
        if var props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any] {
            props.removeValue(forKey: kCGImagePropertyGPSDictionary as String)
            info["properties"] = plain(props)
        } else {
            failures.append("properties: ImageIO returned none")
        }
        let start = Date()
        let options = [kCGImageSourceShouldCacheImmediately: true] as CFDictionary
        if let decoded = CGImageSourceCreateImageAtIndex(source, 0, options) {
            info["decoded"] = [
                "milliseconds": milliseconds(since: start),
                "width": decoded.width, "height": decoded.height,
                "bits_per_component": decoded.bitsPerComponent,
                "bits_per_pixel": decoded.bitsPerPixel,
                "alpha": "\(decoded.alphaInfo.rawValue)",
                "colour_space": decoded.colorSpace.map { "\($0.name ?? "unnamed" as CFString)" } ?? "none",
            ]
        } else {
            failures.append("decode: ImageIO returned no image after \(milliseconds(since: start)) ms")
        }
        var aux: [String: Any] = [:]
        for (key, type) in [("apple", kCGImageAuxiliaryDataTypeHDRGainMap),
                            ("iso", kCGImageAuxiliaryDataTypeISOGainMap)] {
            guard let d = CGImageSourceCopyAuxiliaryDataInfoAtIndex(source, 0, type) as? [String: Any]
            else { continue }
            var entry: [String: Any] = [:]
            if let desc = d[kCGImageAuxiliaryDataInfoDataDescription as String] {
                entry["description"] = plain(desc)
            }
            if let data = d[kCGImageAuxiliaryDataInfoData as String] as? Data {
                entry["bytes"] = data.count
            }
            aux[key] = entry
        }
        info["gain_map_aux"] = aux
    } else {
        failures.append("imageio: cannot open the file")
    }

    // 2. Core Image's normal rendering, as an SDR view.
    if let image = CIImage(contentsOf: src, options: [.applyOrientationProperty: true]) {
        info["sdr_colour_space"] = image.colorSpace.map { "\($0.name ?? "unnamed" as CFString)" } ?? "none"
        info["sdr_content_headroom"] = image.contentHeadroom
        if let cg = render(image, format: .RGBA16, space: displayP3) {
            do { try writeImage(cg, to: dir.appendingPathComponent("sdr.png"), type: .png) }
            catch { failures.append("sdr: \(error.localizedDescription)") }
        } else {
            failures.append("sdr: Core Image rendered nothing")
        }
    } else {
        failures.append("sdr: Core Image cannot read the file")
    }

    // 3. Core Image's HDR rendering: a gain map applied, PQ and HLG as HDR.
    if let hdr = CIImage(contentsOf: src, options: [.applyOrientationProperty: true, .expandToHDR: true]) {
        info["hdr_content_headroom"] = hdr.contentHeadroom
        if let cg = render(hdr, format: .RGBAf, space: linear2020) {
            do { try writeImage(cg, to: dir.appendingPathComponent("hdr.tiff"), type: .tiff) }
            catch { failures.append("hdr: \(error.localizedDescription)") }
        } else {
            failures.append("hdr: Core Image rendered nothing")
        }
    } else {
        failures.append("hdr: Core Image cannot read the file as HDR")
    }

    info["failures"] = failures
    for f in failures { print("   failed: \(f)") }
    let json = try JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
    try json.write(to: dir.appendingPathComponent("info.json"))
    return ["file": name, "failures": failures]
}

guard #available(macOS 15.0, *) else {
    print("needs macOS 15 or later")
    exit(1)
}
for name in names {
    manifest.append(try check(name))
}
let summary: [String: Any] = ["macos": osVersion, "files": manifest]
let json = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
try json.write(to: outDir.appendingPathComponent("manifest.json"))
print("done: \(names.count) files into \(outDir.path)")
