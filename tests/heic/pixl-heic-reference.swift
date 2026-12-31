// pixl-heic-reference.swift: Apple's own reading of iPhone HEICs, made once
// as PIXL's reference (Pass 72). A dev-only tool: never compiled into PIXL,
// never shipped. It reads files and writes renders; it changes nothing.
//
// Needs macOS 15 or later (Core Image's contentHeadroom, expandToHDR and
// applyingGainMap). Run on the Mac:
//
//     swift pixl-heic-reference.swift <folder of HEICs> <out folder>
//
// For each IMG_xxxx.heic it writes <out>/IMG_xxxx/:
//   base_decoded.png   the primary image exactly as ImageIO decodes it: no
//                      orientation applied, no colour conversion, its own
//                      ICC profile embedded.
//   base_upright.png   the primary turned upright the way Apple turns it
//                      (Core Image's applyOrientationProperty), unconverted,
//                      16 bits.
//   hdr_expand.tiff    Core Image's own HDR reading (expandToHDR) at the
//                      file's own content headroom, upright: 32-bit float
//                      RGBA, extended linear Rec.2020, 1.0 = SDR white. On a
//                      file with an ISO 21496-1 map this is Apple's ISO
//                      reading.
//   hdr_legacy_1stop.tiff, hdr_legacy_fullstop.tiff
//                      the base with the map Core Image's auxiliaryHDRGainMap
//                      option returns applied for a display of 2 × SDR white
//                      and for the file's full headroom (applyingGainMap),
//                      upright, the same float format. Named for Apple's
//                      legacy map, but on macOS 27.0 the option returns the
//                      ISO map wherever the file has one (info.json's
//                      gain_map_properties say HDRToneMap); the legacy map
//                      only on files without one. (This comment was corrected
//                      after the run; the code is as it ran.)
//   info.json          the input's SHA-256, what ImageIO says about the file
//                      (its properties without GPS, its gain-map auxiliary
//                      data: the description and the XMP), the headrooms Core
//                      Image read, the macOS version, and every step that
//                      failed and why.
// <out>/manifest.json lists the files and the macOS version.
//
// About 0.9 GB per 12 MP file (each float TIFF is 16 bytes a pixel) and
// 3.5 GB for the 48 MP one. Nothing here is uploaded anywhere.

import CoreImage
import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers

let args = CommandLine.arguments
guard args.count == 3 else {
    print("usage: swift pixl-heic-reference.swift <folder of HEICs> <out folder>")
    exit(2)
}
let inDir = URL(fileURLWithPath: args[1], isDirectory: true)
let outDir = URL(fileURLWithPath: args[2], isDirectory: true)
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

let osVersion = ProcessInfo.processInfo.operatingSystemVersionString
let linear2020 = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!

// No colour management anywhere unless a step names a space: the renders are
// Apple's decode, not Apple's display conversion.
let rawContext = CIContext(options: [
    .workingColorSpace: NSNull(),
    .outputColorSpace: NSNull(),
    .workingFormat: CIFormat.RGBAf,
    .cacheIntermediates: false,
])
// The HDR renders: float working space, out into extended linear Rec.2020.
let hdrContext = CIContext(options: [
    .workingFormat: CIFormat.RGBAf,
    .cacheIntermediates: false,
])

func writeImage(_ image: CGImage, to url: URL, type: UTType) throws {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil)
    else { throw NSError(domain: "pixl", code: 1, userInfo: [NSLocalizedDescriptionKey: "cannot create \(url.lastPathComponent)"]) }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest)
    else { throw NSError(domain: "pixl", code: 2, userInfo: [NSLocalizedDescriptionKey: "cannot write \(url.lastPathComponent)"]) }
}

// JSON can hold only plain values; ImageIO's dictionaries hold CF numbers,
// strings, arrays, dictionaries and data.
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

func extentOf(_ image: CIImage) -> [String: Double] {
    let e = image.extent
    return ["x": e.origin.x, "y": e.origin.y, "width": e.size.width, "height": e.size.height]
}

let names = try FileManager.default.contentsOfDirectory(atPath: inDir.path)
    .filter { $0.lowercased().hasSuffix(".heic") }
    .sorted()
var manifest: [[String: Any]] = []

@available(macOS 15.0, *)
func reference(_ name: String) throws -> [String: Any] {
    let src = inDir.appendingPathComponent(name)
    let stem = (name as NSString).deletingPathExtension
    let dir = outDir.appendingPathComponent(stem, isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    var info: [String: Any] = ["file": name, "macos": osVersion]
    var failures: [String] = []
    print("== \(name)")
    if let bytes = try? Data(contentsOf: src) {
        info["sha256"] = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    }

    // 1. ImageIO: the properties and the primary image as decoded.
    if let source = CGImageSourceCreateWithURL(src as CFURL, nil) {
        info["image_count"] = CGImageSourceGetCount(source)
        if var props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any] {
            // Where the picture was taken stays on the Mac.
            props.removeValue(forKey: kCGImagePropertyGPSDictionary as String)
            info["properties"] = plain(props)
        }
        if let decoded = CGImageSourceCreateImageAtIndex(source, 0, nil) {
            info["decoded"] = [
                "width": decoded.width, "height": decoded.height,
                "bits_per_component": decoded.bitsPerComponent,
                "bits_per_pixel": decoded.bitsPerPixel,
                "colour_space": decoded.colorSpace.map { "\($0.name ?? "unnamed" as CFString)" } ?? "none",
            ]
            do { try writeImage(decoded, to: dir.appendingPathComponent("base_decoded.png"), type: .png) }
            catch { failures.append("base_decoded: \(error.localizedDescription)") }
        } else {
            failures.append("base_decoded: ImageIO returned no image")
        }
        // The gain maps as ImageIO sees them: Apple's own and the ISO one.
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
            if let meta = d[kCGImageAuxiliaryDataInfoMetadata as String],
               CFGetTypeID(meta as CFTypeRef) == CGImageMetadataGetTypeID(),
               let xmp = CGImageMetadataCreateXMPData(meta as! CGImageMetadata, nil) {
                entry["xmp"] = String(decoding: xmp as Data, as: UTF8.self)
            }
            aux[key] = entry
        }
        info["gain_map_aux"] = aux
    } else {
        failures.append("imageio: cannot open the file")
    }

    // 2. Core Image, upright, unconverted.
    if let base = CIImage(contentsOf: src, options: [.applyOrientationProperty: true]) {
        info["upright_extent"] = extentOf(base)
        let space = base.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!
        info["upright_colour_space"] = "\(space.name ?? "unnamed" as CFString)"
        if let cg = rawContext.createCGImage(base, from: base.extent, format: .RGBA16, colorSpace: space) {
            do { try writeImage(cg, to: dir.appendingPathComponent("base_upright.png"), type: .png) }
            catch { failures.append("base_upright: \(error.localizedDescription)") }
        } else {
            failures.append("base_upright: Core Image rendered nothing")
        }

        // 3. Core Image's HDR reading at the file's own headroom.
        if let hdr = CIImage(contentsOf: src, options: [.applyOrientationProperty: true, .expandToHDR: true]) {
            info["expand_content_headroom"] = hdr.contentHeadroom
            info["expand_extent"] = extentOf(hdr)
            if let cg = hdrContext.createCGImage(hdr, from: hdr.extent, format: .RGBAf, colorSpace: linear2020) {
                do { try writeImage(cg, to: dir.appendingPathComponent("hdr_expand.tiff"), type: .tiff) }
                catch { failures.append("hdr_expand: \(error.localizedDescription)") }
            } else {
                failures.append("hdr_expand: Core Image rendered nothing")
            }
        } else {
            failures.append("hdr_expand: Core Image could not read the file as HDR")
        }

        // 4. Apple's own gain map applied for stated display headrooms.
        if let map = CIImage(contentsOf: src, options: [.applyOrientationProperty: true, .auxiliaryHDRGainMap: true]) {
            info["gain_map_extent"] = extentOf(map)
            info["gain_map_properties"] = plain(map.properties)
            let full = (info["expand_content_headroom"] as? Float).map { Double($0) } ?? 0
            var stops: [Double] = [1.0]
            if full > 1 { stops.append(log2(full)) }
            var applied: [[String: Any]] = []
            for (i, s) in stops.enumerated() {
                let label = i == 0 ? "legacy_1stop" : "legacy_fullstop"
                let out = base.applyingGainMap(map, headroom: Float(pow(2.0, s)))
                applied.append(["file": "hdr_\(label).tiff", "stops": s,
                                "headroom": pow(2.0, s), "content_headroom": out.contentHeadroom])
                if let cg = hdrContext.createCGImage(out, from: out.extent, format: .RGBAf, colorSpace: linear2020) {
                    do { try writeImage(cg, to: dir.appendingPathComponent("hdr_\(label).tiff"), type: .tiff) }
                    catch { failures.append("hdr_\(label): \(error.localizedDescription)") }
                } else {
                    failures.append("hdr_\(label): Core Image rendered nothing")
                }
            }
            info["applied"] = applied
        } else {
            failures.append("gain_map: Core Image found no HDR gain map")
        }
    } else {
        failures.append("coreimage: cannot read the file")
    }

    info["failures"] = failures
    for f in failures { print("   failed: \(f)") }
    let json = try JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
    try json.write(to: dir.appendingPathComponent("info.json"))
    return ["file": name, "failures": failures.count]
}

guard #available(macOS 15.0, *) else {
    print("needs macOS 15 or later")
    exit(1)
}
for name in names {
    manifest.append(try reference(name))
}

let summary: [String: Any] = ["macos": osVersion, "files": manifest]
let json = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
try json.write(to: outDir.appendingPathComponent("manifest.json"))
print("done: \(names.count) files into \(outDir.path)")
