#if canImport(UIKit)
import SwiftUI

@main
struct AlbaApp: App {
    @StateObject private var store = AppStore()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(store)
                .preferredColorScheme(store.day ? .light : .dark)
                .tint(store.palette.accent)
                .onOpenURL { url in
                    // alba:// 链接：打开灵感页
                    if url.scheme == "alba" { store.goto(.inspiration) }
                }
        }
    }
}
#endif
