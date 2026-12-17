#if canImport(UIKit)
import SwiftUI
import UIKit

/// 暗房配色：夜间是 ISO 3664 式的中性深灰，日间是中性浅灰，强调色是晨曦琥珀金。
/// 色值与 alba-mobile-nsh/src/ui.tsx 一致，两个手机端看起来是同一个产品。
struct Palette: Sendable {
    var bg, panel, field, fg, quiet, accent, error: Color

    static let night = Palette(bg: Color(hex: 0x18181A), panel: Color(hex: 0x232325), field: Color(hex: 0x303033),
                               fg: Color(hex: 0xF4F4F5), quiet: Color(hex: 0xB4B4B8), accent: Color(hex: 0xE5A93B),
                               error: Color(hex: 0xFF9787))
    static let day = Palette(bg: Color(hex: 0xD6D6D7), panel: Color(hex: 0xECECED), field: Color(hex: 0xFFFFFF),
                             fg: Color(hex: 0x1C1C1E), quiet: Color(hex: 0x56565B), accent: Color(hex: 0x865000),
                             error: Color(hex: 0xA32C19))
    /// 按钮高亮底色两种环境都用琥珀金，上面的字用近黑。
    static let amber = Color(hex: 0xE5A93B)
    static let onAmber = Color(hex: 0x191817)
}

extension Color {
    init(hex: UInt32) {
        self.init(.sRGB, red: Double((hex >> 16) & 0xFF) / 255, green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255, opacity: 1)
    }
    /// 电脑给的色板 "#RRGGBB"。
    init?(css: String) {
        var s = css.trimmingCharacters(in: .whitespaces)
        if s.hasPrefix("#") { s.removeFirst() }
        guard s.count == 6, let v = UInt32(s, radix: 16) else { return nil }
        self.init(hex: v)
    }
}

/// 圆角面板。
struct Panel<Content: View>: View {
    @EnvironmentObject var store: AppStore
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: 12) { content }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(store.palette.panel, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }
}

/// 文字：常规 / 次要 / 强调 / 错误。
struct Txt: View {
    @EnvironmentObject var store: AppStore
    enum Tone { case normal, muted, accent, error }
    var text: String
    var size: CGFloat = 15
    var tone: Tone = .normal
    var bold = false
    init(_ text: String, size: CGFloat = 15, tone: Tone = .normal, bold: Bool = false) {
        self.text = text
        self.size = size
        self.tone = tone
        self.bold = bold
    }
    var body: some View {
        Text(text)
            .font(.system(size: size, weight: bold ? .semibold : .regular))
            .foregroundStyle(color)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
    var color: Color {
        switch tone {
        case .normal: store.palette.fg
        case .muted: store.palette.quiet
        case .accent: store.palette.accent
        case .error: store.palette.error
        }
    }
}

/// 胶囊按钮：高亮时琥珀金底。
struct Pill: View {
    @EnvironmentObject var store: AppStore
    var label: String
    var active = false
    var disabled = false
    var grow = false
    var action: () async throws -> Void
    init(_ label: String, active: Bool = false, disabled: Bool = false, grow: Bool = false,
         action: @escaping () async throws -> Void) {
        self.label = label
        self.active = active
        self.disabled = disabled
        self.grow = grow
        self.action = action
    }
    var body: some View {
        Button {
            store.run(action)
        } label: {
            Text(label)
                .font(.system(size: 14, weight: active ? .semibold : .medium))
                .foregroundStyle(active ? Palette.onAmber : store.palette.fg)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .padding(.horizontal, 12)
                .frame(maxWidth: grow ? .infinity : nil, minHeight: 44)
                .background(active ? Palette.amber : store.palette.field,
                            in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
        .buttonStyle(PressStyle())
        .disabled(disabled)
        .opacity(disabled ? 0.5 : 1)
        .accessibilityLabel(label)
    }
}

struct PressStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.opacity(configuration.isPressed ? 0.62 : 1)
    }
}

/// 输入框。
struct Field: View {
    @EnvironmentObject var store: AppStore
    var hint: String
    @Binding var text: String
    var multi = false
    var keyboard: UIKeyboardType = .default
    var body: some View {
        Group {
            if multi {
                TextField("", text: $text, prompt: Text(hint).foregroundStyle(store.palette.quiet), axis: .vertical)
                    .lineLimit(3...6)
            } else {
                TextField("", text: $text, prompt: Text(hint).foregroundStyle(store.palette.quiet))
            }
        }
        .keyboardType(keyboard)
        .textInputAutocapitalization(.never)
        .autocorrectionDisabled()
        .font(.system(size: 15))
        .foregroundStyle(store.palette.fg)
        .padding(.horizontal, 12)
        .padding(.vertical, 12)
        .frame(minHeight: multi ? 78 : 48, alignment: .topLeading)
        .background(store.palette.field, in: RoundedRectangle(cornerRadius: 11, style: .continuous))
    }
}

/// 从电脑读取的缩略图。
struct Thumb: View {
    @EnvironmentObject var store: AppStore
    var path: String
    var height: CGFloat?
    var contain = false
    @State private var image: UIImage?
    @State private var error = ""
    @State private var attempt = 0
    /// 当前显示的图属于哪台电脑；换了电脑就不再显示旧图。
    @State private var shownFor = ""

    var body: some View {
        ZStack {
            store.palette.bg
            if let image {
                Image(uiImage: image)
                    .resizable()
                    .aspectRatio(contentMode: contain ? .fit : .fill)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipped()
            } else if !error.isEmpty {
                VStack(spacing: 8) {
                    Text(error).font(.system(size: 12)).foregroundStyle(store.palette.error).multilineTextAlignment(.center)
                    Pill("重试预览") { attempt += 1 }
                }
                .padding(12)
            } else {
                ProgressView().tint(store.palette.quiet)
            }
        }
        .frame(maxWidth: .infinity)
        .frame(height: height)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .task(id: "\(store.activeId)#\(path)#\(attempt)#\(store.thumbEpoch)") {
            error = ""
            let owner = store.activeId
            if image != nil, owner != shownFor { image = nil }
            do {
                image = try await store.thumbnail(path)
                shownFor = owner
            } catch is CancellationError {
                return
            } catch {
                if image == nil { self.error = store.describe(error) }
            }
        }
    }
}

enum Haptic {
    @MainActor static func selection() { UISelectionFeedbackGenerator().selectionChanged() }
    @MainActor static func success() { UINotificationFeedbackGenerator().notificationOccurred(.success) }
    @MainActor static func failure() { UINotificationFeedbackGenerator().notificationOccurred(.error) }
}
#endif
