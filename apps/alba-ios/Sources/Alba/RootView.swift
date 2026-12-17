#if canImport(UIKit)
import SwiftUI

struct RootView: View {
    @EnvironmentObject var store: AppStore
    @Environment(\.scenePhase) private var phase

    var body: some View {
        VStack(spacing: 0) {
            header
            banner
            TabView(selection: Binding(get: { store.section }, set: { store.goto($0) })) {
                InspirationView()
                    .tabItem { SwiftUI.Label(Tab.inspiration.title, systemImage: Tab.inspiration.symbol) }
                    .badge(store.pending.count)
                    .tag(Tab.inspiration)
                StudioView()
                    .tabItem { SwiftUI.Label(Tab.studio.title, systemImage: Tab.studio.symbol) }
                    .tag(Tab.studio)
                SettingsView()
                    .tabItem { SwiftUI.Label(Tab.devices.title, systemImage: Tab.devices.symbol) }
                    .tag(Tab.devices)
            }
            .toolbarBackground(store.palette.bg, for: .tabBar)
            .toolbarBackground(.visible, for: .tabBar)
        }
        .background(store.palette.bg.ignoresSafeArea())
        .fullScreenCover(isPresented: Binding(get: { store.selected != nil }, set: { if !$0 { store.selected = nil } })) {
            ReviewView()
                .environmentObject(store)
                .preferredColorScheme(store.day ? .light : .dark)
        }
        // 前台时每 5 秒同步一次；切到后台就停
        .task(id: phase == .active) {
            guard phase == .active else { return }
            await store.sync(full: true)
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 5_000_000_000)
                if Task.isCancelled { break }
                await store.sync()
            }
        }
    }

    var header: some View {
        HStack(alignment: .center) {
            VStack(alignment: .leading, spacing: 4) {
                Text("ALBA 晨曦")
                    .font(.system(size: 13, weight: .semibold))
                    .kerning(1.2)
                    .foregroundStyle(store.palette.accent)
                Text(store.section.heading)
                    .font(.system(size: 28, weight: .bold))
                    .foregroundStyle(store.palette.fg)
            }
            Spacer()
            StatusCapsule()
        }
        .padding(.horizontal, 16)
        .padding(.top, 8)
        .padding(.bottom, 14)
    }

    @ViewBuilder var banner: some View {
        let text = !store.failure.isEmpty ? store.failure : !store.networkError.isEmpty ? store.networkError : store.notice
        if !text.isEmpty {
            let bad = !store.failure.isEmpty || !store.networkError.isEmpty
            Button {
                store.failure = ""
                store.notice = ""
            } label: {
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: bad ? "exclamationmark.circle.fill" : "checkmark.circle.fill")
                        .foregroundStyle(bad ? store.palette.error : store.palette.accent)
                    Text(text)
                        .font(.system(size: 14))
                        .foregroundStyle(store.palette.fg)
                        .multilineTextAlignment(.leading)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(12)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder((bad ? store.palette.error : store.palette.accent).opacity(0.45), lineWidth: 1))
            }
            .buttonStyle(PressStyle())
            .padding(.horizontal, 16)
            .padding(.bottom, 10)
            .transition(.move(edge: .top).combined(with: .opacity))
            .accessibilityHint("点一下关闭提示")
        }
    }
}

/// 右上角连接状态：在线 / 重新连接 / 未配对。
struct StatusCapsule: View {
    @EnvironmentObject var store: AppStore
    var body: some View {
        Button {
            if store.session != nil {
                store.run { await store.refresh() }
            } else {
                store.goto(.devices)
            }
        } label: {
            HStack(spacing: 6) {
                Circle().fill(dot).frame(width: 8, height: 8)
                Text(title).font(.system(size: 14, weight: .medium)).foregroundStyle(store.palette.fg)
            }
            .padding(.horizontal, 14)
            .frame(minHeight: 36)
            .background(.ultraThinMaterial, in: Capsule())
            .overlay(Capsule().strokeBorder(store.palette.quiet.opacity(0.25), lineWidth: 1))
        }
        .buttonStyle(PressStyle())
    }
    var title: String {
        guard store.session != nil else { return "未配对" }
        return store.online ? "在线 · 刷新" : "重新连接"
    }
    var dot: Color {
        guard store.session != nil else { return store.palette.quiet }
        return store.online ? Color(hex: 0x6FCF7F) : store.palette.error
    }
}
#endif
