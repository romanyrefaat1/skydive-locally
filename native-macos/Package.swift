// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "MacAgentNative",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "MacAgentNativeCore", targets: ["MacAgentNativeCore"]),
        .executable(name: "MacAgentNative", targets: ["MacAgentNative"])
    ],
    dependencies: [
        .package(url: "https://github.com/FluidInference/FluidAudio.git", from: "0.12.4")
    ],
    targets: [
        .target(
            name: "MacAgentNativeCore",
            dependencies: [
                .product(name: "FluidAudio", package: "FluidAudio")
            ]
        ),
        .executableTarget(
            name: "MacAgentNative",
            dependencies: ["MacAgentNativeCore"]
        ),
        .testTarget(
            name: "MacAgentNativeTests",
            dependencies: ["MacAgentNativeCore"]
        )
    ]
)
