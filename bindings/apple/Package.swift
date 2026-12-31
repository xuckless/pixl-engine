// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "Pixl",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [.library(name: "Pixl", targets: ["Pixl"])],
    targets: [
        // Built by build.sh from ../c.
        .binaryTarget(name: "PixlC", path: "PixlC.xcframework"),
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
