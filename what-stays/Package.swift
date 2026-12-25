// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "WhatStays",
    platforms: [.macOS(.v15)],
    targets: [
        .executableTarget(
            name: "WhatStays",
            path: "Sources/WhatStays",
            swiftSettings: [.swiftLanguageMode(.v5), .unsafeFlags(["-Ounchecked"], .when(configuration: .release))]
        )
    ]
)
