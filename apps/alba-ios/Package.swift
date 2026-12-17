// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "Alba",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        // xtool 约定：唯一的 library 产品就是 App 本体。
        .library(name: "Alba", targets: ["Alba"]),
    ],
    targets: [
        // 协议、地址规则、离线队列：只依赖 Foundation，Linux 上也能 swift test。
        .target(name: "AlbaCore"),
        // 界面：SwiftUI / UIKit / PhotosUI / Security，只在 iOS 上编译。
        .target(name: "Alba", dependencies: ["AlbaCore"]),
        .testTarget(name: "AlbaCoreTests", dependencies: ["AlbaCore"]),
    ]
)
