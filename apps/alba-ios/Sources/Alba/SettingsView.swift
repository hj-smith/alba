#if canImport(UIKit)
import AlbaCore
import SwiftUI

/// 配对电脑、数据保护说明、审片环境明暗、收图方式。
struct SettingsView: View {
    @EnvironmentObject var store: AppStore

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                pairing
                Panel {
                    Txt("手机上的数据保护", bold: true)
                    Txt("连接凭证存放在这台 iPhone 的钥匙串里，只对这台电脑有效；手机开机解锁后本应用才能读取，不会随 iCloud 或备份转到别的设备。待发送的照片、备注和标签放在应用自己的私有空间里，其他应用读不到；照片送达电脑、不再需要后会自动从手机上删除。",
                        size: 13, tone: .muted)
                }
                if !store.recoverable.isEmpty {
                    Panel {
                        Txt("上次配对留下的灵感", bold: true)
                        Txt("这台电脑的名称和地址没变，但已经重新配对过。确认是同一台电脑后，可以逐张继续发送。", tone: .muted)
                        ForEach(store.recoverable) { row in
                            Pill("恢复同步 · " + (row.note.isEmpty ? row.filename : row.note), grow: true) {
                                try await store.assign(row)
                            }
                        }
                    }
                }
                Panel {
                    Txt("审片环境", bold: true)
                    Pill(store.day ? "切换至夜间暗房" : "切换至日间中性灰", grow: true) { store.toggleDay() }
                    Txt("没网时灵感会先存在手机上，联网并打开应用后自动发送。打星、留用和淘汰会直接保存到电脑；修图由电脑完成，手机只看预览。",
                        tone: .muted)
                }
                Panel {
                    Txt("从相册收图", bold: true)
                    Txt("在“灵感”页点“从相册选图”，一次最多选 16 张；也可以直接拍照。照片会先存在手机上，写好备注再发给电脑。")
                    Txt("小红书、Instagram 如果只分享网址，请先把有权使用的图片存到相册，再从相册选图。", tone: .muted)
                }
                Txt("Alba 晨曦 iPhone 版 " + version, size: 12, tone: .muted)
                    .padding(.horizontal, 4)
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 24)
        }
        .scrollDismissesKeyboard(.interactively)
        .background(store.palette.bg)
    }

    var version: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? ""
    }

    var pairing: some View {
        Panel {
            Txt(store.session?.serverName ?? "连接电脑", size: 19, bold: true)
            if let s = store.session {
                Txt(s.base, tone: .muted)
                Txt(store.online ? "已配对 · 在线" : "已配对 · 等待连接")
            } else {
                Txt("在电脑端打开“连接手机”，把那里显示的电脑地址和 6 位配对码填到下面。", tone: .muted)
                Field(hint: "电脑地址，如 192.168.1.8:8787", text: $store.address, keyboard: .URL)
                Txt("照抄电脑上显示的地址即可。同一局域网内可直接连接；通过公网连接时会自动使用加密连接（HTTPS）。",
                    size: 13, tone: .muted)
                Field(hint: "6 位配对码", text: Binding(get: { store.code }, set: { store.code = String($0.filter(\.isNumber).prefix(6)) }),
                      keyboard: .numberPad)
            }
            HStack(spacing: 8) {
                if store.session == nil {
                    Pill("配对", active: true, disabled: store.busy, grow: true) { try await store.pair() }
                }
                Pill("测试连接", grow: true) { try await store.check() }
                if store.session != nil {
                    Pill("解除配对", disabled: store.busy, grow: true) { store.unpair() }
                }
            }
            Txt("为了保护隐私，通过公网连接电脑时仅支持加密连接（HTTPS）；同一局域网内可直接连接，但同一网络里的其他设备有可能看到传输的照片和备注，请只在家里、工作室等可信网络中使用。解除配对后，如想让这台手机彻底无法再访问电脑，请在电脑端“连接手机”里移除它。",
                size: 13, tone: .muted)
        }
    }
}
#endif
