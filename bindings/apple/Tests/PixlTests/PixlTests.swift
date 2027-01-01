import XCTest
import Metal
import PixlC
@testable import Pixl

final class PixlTests: XCTestCase {
    private func solid(_ rgb: [Double]) throws -> PixlObject {
        let node = String(repeating: "0", count: 31) + "1"
        let graph: [String: Any] = [
            "nodes": [[
                "uid": node, "name": "solid", "curves": [Any](), "inputs": [Any](),
                "kind": ["Solid": [
                    "rect": ["x": 0, "y": 0, "width": 4, "height": 2], "rgb": rgb, "alpha": 1,
                    "colour": ["headroom_nits": NSNull(), "referred": "Display", "unbounded": false],
                ]],
            ]],
            "outputs": [["name": "picture", "from": node]],
        ]
        return try Pixl.call("graph", ["graph": graph]).objects["graph"]!
    }

    private func render(_ placement: Any) -> [String: Any] {
        [
            "outputs": ["picture"], "keep": [String](), "at": ["ticks": 0, "timescale": 1],
            "span": "Instant", "roi": NSNull(), "scale": ["num": 1, "den": 1],
            "placement": placement, "threads": ["Scoped": 2], "limits": NSNull(),
        ]
    }

    func testARenderComesBackAsFloats() async throws {
        let made = try await Pixl.cancellable("render", render("Cpu"), ["graph": try solid([0.25, 0.5, 0.75])])
        let first = made.objects["outputs/picture/rgb"]!.withFloats { Array($0.prefix(3)) }
        XCTAssertEqual(first, [0.25, 0.5, 0.75])
    }

    func testARefusalNamesItsField() throws {
        XCTAssertThrowsError(try Pixl.call("render", render(["Gpu": ["fast": [String](), "device_outputs": [String]()]]), ["graph": try solid([0, 0, 0])])) {
            XCTAssertEqual(($0 as? PixlError)?.field, "gpu")
        }
    }

    func testACallThatTakesNoCancelStillRuns() async throws {
        let graph = try solid([0, 0, 0])
        let made = try await Pixl.cancellable("graph_json", [:], ["graph": graph])
        XCTAssertNotNil((made.report as? [String: Any])?["nodes"])
    }

    func testARequestThatIsNotJsonIsRefused() {
        XCTAssertThrowsError(try Pixl.call("graph_json", ["x": Double.nan])) {
            XCTAssertEqual(($0 as? PixlError)?.field, "request")
        }
    }

    func testARenderDrawsIntoAMetalTexture() throws {
        let gpu = try Pixl.call("gpu", ["spec": ["backend": "Metal", "adapter": "HighPerformance"]]).objects["gpu"]!
        let wanted = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: 4, height: 2, mipmapped: false)
        wanted.storageMode = .shared
        wanted.usage = [.shaderRead, .shaderWrite]
        let texture = gpu.metalDevice!.makeTexture(descriptor: wanted)!
        _ = try Pixl.call("render", render(["Gpu": ["fast": [String](), "device_outputs": [String]()]]), [
            "graph": try solid([0.25, 0.5, 0.75]), "gpu": gpu, "textures/picture": try Pixl.texture(texture, on: gpu),
        ])
        var pixel = [Float](repeating: 0, count: 4)
        texture.getBytes(&pixel, bytesPerRow: 16, from: MTLRegionMake2D(3, 1, 1, 1), mipmapLevel: 0)
        XCTAssertEqual(pixel, [0.25, 0.5, 0.75, 1])
    }
}
