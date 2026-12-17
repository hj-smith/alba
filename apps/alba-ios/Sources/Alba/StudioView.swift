#if canImport(UIKit)
import AlbaCore
import SwiftUI

/// 沙发审片台：最近出片、智能批量精修、修图任务。
struct StudioView: View {
    @EnvironmentObject var store: AppStore
    @State private var mode = 0
    @State private var grid = true
    @State private var allJobs = false

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 16) {
                if store.session == nil {
                    Pill("连接电脑查看最近出片", grow: true) { store.goto(.devices) }
                } else {
                    HStack(spacing: 8) {
                        Pill("最近出片", active: mode == 0, grow: true) { mode = 0 }
                        Pill("批量修图", active: mode == 1, grow: true) { mode = 1 }
                    }
                    if mode == 1 { BatchPanel() }
                    if !store.jobs.isEmpty { jobsPanel }
                    HStack {
                        Text("最近出片 · \(store.photos.count)")
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundStyle(store.palette.fg)
                        Spacer()
                        if !store.photos.isEmpty {
                            Picker("排列", selection: $grid) {
                                Image(systemName: "square.grid.2x2").tag(true)
                                Image(systemName: "list.bullet").tag(false)
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 96)
                        }
                    }
                    if store.photos.isEmpty {
                        Txt("电脑导出照片后，就可以在这里打星、留用或淘汰。", tone: .muted)
                    } else if grid {
                        LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)],
                                  spacing: 14) {
                            ForEach(store.photos) { photo in tile(photo, height: 150) }
                        }
                    } else {
                        ForEach(store.photos) { photo in tile(photo, height: 212) }
                    }
                }
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 24)
        }
        .refreshable { await store.refresh() }
        .background(store.palette.bg)
    }

    func tile(_ photo: Photo, height: CGFloat) -> some View {
        Button {
            store.selected = photo.id
            Haptic.selection()
        } label: {
            VStack(alignment: .leading, spacing: 6) {
                Thumb(path: Paths.thumb(gallery: photo.id), height: height)
                Text(photo.filename)
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(store.palette.fg)
                    .lineLimit(1)
                Text(photo.marks + (photo.recipe_label.map { " " + $0 } ?? ""))
                    .font(.system(size: 13))
                    .foregroundStyle(store.palette.accent)
                    .lineLimit(1)
            }
        }
        .buttonStyle(PressStyle())
        .accessibilityLabel(photo.filename + "，" + photo.marks)
    }

    var jobsPanel: some View {
        Panel {
            Txt("修图任务 · \(store.jobs.count)", bold: true)
            ForEach(allJobs ? store.jobs : Array(store.jobs.prefix(3))) { job in
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: job.isTerminal ? (job.isFailure ? "exclamationmark.triangle" : "checkmark.circle")
                        : "hourglass")
                        .foregroundStyle(job.isFailure ? store.palette.error : store.palette.accent)
                        .frame(width: 18)
                    Txt(job.kindLabel + " · " + job.statusText, size: 14, tone: job.isFailure ? .error : .normal)
                }
            }
            if store.jobs.count > 3 {
                Pill(allJobs ? "收起任务" : "查看全部任务") { allJobs.toggle() }
            }
        }
    }
}

/// 智能批量精修：4 种风格 × 3 档变化程度。
struct BatchPanel: View {
    @EnvironmentObject var store: AppStore
    @State private var style: Persona = .commercial
    @State private var spread = 0.55
    static let levels: [(Double, String)] = [(0.2, "统一 20%"), (0.55, "均衡 55%"), (0.85, "多变 85%")]

    var body: some View {
        Panel {
            Txt("智能批量精修（按片定制风格）", size: 18, bold: true)
            Txt("先在电脑上选好要修的那批照片，再在这里选风格，以及每张之间的变化程度。", tone: .muted)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                ForEach(Persona.allCases, id: \.self) { p in
                    Pill(p.label, active: style == p, grow: true) { style = p }
                }
            }
            HStack(spacing: 8) {
                ForEach(Self.levels, id: \.0) { level in
                    Pill(level.1, active: spread == level.0, grow: true) { spread = level.0 }
                }
            }
            Pill("开始批量精修", active: true, disabled: store.sending, grow: true) {
                try await store.command(.heteroBatch(persona: style, diversity: spread))
            }
        }
    }
}

/// 单张审片：全屏看图、1–5 星、留用/淘汰、发送到电脑高清重算。
struct ReviewView: View {
    @EnvironmentObject var store: AppStore
    @State private var prompt = ""
    @State private var full = false
    static let shortcuts = ["压高光提暗部", "通透电影暖金", "低饱和银盐黑白", "锐化通透风光"]

    var body: some View {
        ZStack(alignment: .top) {
            store.palette.bg.ignoresSafeArea()
            if let item = store.photo {
                VStack(spacing: 12) {
                    HStack(spacing: 10) {
                        Pill("返回") { if full { full = false } else { store.selected = nil } }
                        Text(item.filename)
                            .font(.system(size: 15, weight: .semibold))
                            .foregroundStyle(store.palette.fg)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        if !full { Pill("全屏") { full = true } }
                    }
                    .padding(.horizontal, 16)
                    .padding(.top, 8)
                    if !store.failure.isEmpty || !store.notice.isEmpty {
                        Txt(store.failure.isEmpty ? store.notice : store.failure, size: 14,
                            tone: store.failure.isEmpty ? .accent : .error)
                            .padding(.horizontal, 16)
                            .onTapGesture { store.failure = ""; store.notice = "" }
                    }
                    if full {
                        Thumb(path: Paths.thumb(gallery: item.id), contain: true)
                            .frame(maxHeight: .infinity)
                            .onTapGesture { full = false }
                    } else {
                        ScrollView { details(item).padding(.horizontal, 16).padding(.bottom, 24) }
                            .scrollDismissesKeyboard(.interactively)
                    }
                }
            }
        }
    }

    func details(_ item: Photo) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            Thumb(path: Paths.thumb(gallery: item.id), height: 310, contain: true)
                .onTapGesture { full = true }
            HStack(spacing: 0) {
                ForEach(1...5, id: \.self) { star in
                    Button {
                        store.run { try await store.review(rating: star) }
                    } label: {
                        Image(systemName: star <= item.rating ? "star.fill" : "star")
                            .font(.system(size: 28))
                            .foregroundStyle(star <= item.rating ? store.palette.accent : store.palette.quiet)
                            .frame(maxWidth: .infinity, minHeight: 48)
                    }
                    .buttonStyle(PressStyle())
                    .disabled(store.reviewing)
                    .accessibilityLabel("\(star) 星")
                }
            }
            HStack(spacing: 8) {
                Pill("留用", active: item.flag == 1, disabled: store.reviewing, grow: true) {
                    try await store.review(flag: item.flag == 1 ? 0 : 1)
                }
                Pill("淘汰", active: item.flag == -1, disabled: store.reviewing, grow: true) {
                    try await store.review(flag: item.flag == -1 ? 0 : -1)
                }
            }
            Panel {
                Txt("让电脑重新生成高清照片", size: 18, bold: true)
                Field(hint: "希望电脑怎样调整这张照片？", text: $prompt, multi: true)
                LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                    ForEach(Self.shortcuts, id: \.self) { s in
                        Pill(s, active: prompt == s, grow: true) { prompt = s }
                    }
                }
                Pill("让电脑重新处理这张照片", active: true,
                     disabled: store.sending || prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, grow: true) {
                    try await store.command(.redevelop(targetId: item.id,
                                                       prompt: prompt.trimmingCharacters(in: .whitespacesAndNewlines)))
                }
            }
        }
    }
}
#endif
