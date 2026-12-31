// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "Pixl",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [.library(name: "Pixl", targets: ["Pixl"])],
    targets: [
        // From a release, or `ci/package.sh ios`.
        .binaryTarget(name: "PixlC", path: "Pixl.xcframework"),
        .target(
            name: "Pixl",
            dependencies: ["PixlC"],
            // What a static library leaves to the link.
            linkerSettings: [
                .linkedLibrary("c++"),
                .linkedFramework("CoreFoundation"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("Foundation"),
                .linkedFramework("ImageIO"),
                .linkedFramework("IOSurface"),
                .linkedFramework("Metal"),
                .linkedFramework("QuartzCore"),
            ]
        ),
        .testTarget(name: "PixlTests", dependencies: ["Pixl"]),
    ]
)
