#if canImport(UIKit)
import AlbaCore
import PhotosUI
import SwiftUI
import UIKit

struct InspirationView: View {
    @EnvironmentObject var store: AppStore

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 16) {
                EditorPanel()
                if store.editing == nil {
                    if store.session == nil {
                        Pill("配对电脑", grow: true) { store.goto(.devices) }
                    }
                    ForEach(store.pending) { PendingRow(row: $0) }
                    ForEach(store.unassigned) { PendingRow(row: $0) }
                    if !store.library.isEmpty {
                        Text("电脑灵感库 · \(store.library.count)")
                            .font(.system(size: 19, weight: .semibold))
                            .foregroundStyle(store.palette.fg)
                            .padding(.top, 4)
                        ForEach(store.library) { InspirationCard(item: $0) }
                    }
                }
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 24)
        }
        .scrollDismissesKeyboard(.interactively)
        .refreshable { await store.refresh() }
        .background(store.palette.bg)
    }
}

/// 选图、写备注、喜欢/避雷、存入灵感库。
struct EditorPanel: View {
    @EnvironmentObject var store: AppStore
    @State private var picked: [PhotosPickerItem] = []
    @State private var camera = false

    var body: some View {
        Panel {
            if store.editing == nil {
                HStack(spacing: 8) {
                    PhotosPicker(selection: $picked, maxSelectionCount: 16, matching: .images) {
                        Text("从相册选图")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(Palette.onAmber)
                            .frame(maxWidth: .infinity, minHeight: 44)
                            .background(Palette.amber, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    }
                    .buttonStyle(PressStyle())
                    Pill("拍照", grow: true) {
                        guard UIImagePickerController.isSourceTypeAvailable(.camera) else {
                            throw AlbaError("这台手机现在用不了相机，请从相册选图")
                        }
                        camera = true
                    }
                }
            }
            if store.drafts.isEmpty && store.editing == nil {
                Txt("遇见喜欢的光影，记下想保留的细节。不联网也能收下照片。", tone: .muted)
            } else {
                Txt(store.editing != nil ? "编辑灵感" : "待整理 · \(store.drafts.count) 张", bold: true)
                if let patch = store.editing?.patch {
                    Thumb(path: Paths.thumb(inspiration: patch), height: 158, contain: true)
                }
                if let preview = store.preview {
                    Image(uiImage: preview)
                        .resizable()
                        .scaledToFit()
                        .frame(maxWidth: .infinity, maxHeight: 200)
                        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
                Field(hint: "你喜欢或希望避开什么？", text: $store.note, multi: true)
                Field(hint: "心情、风格标签，用逗号分隔", text: $store.tags)
                HStack(spacing: 8) {
                    Pill("喜欢", active: store.preference == .like || store.preference == .love, grow: true) {
                        store.preference = .like
                    }
                    Pill("避雷", active: store.preference == .dislike, grow: true) { store.preference = .dislike }
                }
                HStack(spacing: 8) {
                    Pill(store.editing != nil ? "取消" : "移除选图", disabled: store.busy) {
                        if store.editing != nil { store.closeEdit() } else { try store.skip() }
                    }
                    Pill(store.editing != nil ? "保存修改" : "存入灵感库", active: true, disabled: store.busy, grow: true) {
                        try await store.saveDraft()
                    }
                }
            }
        }
        .onChange(of: picked) { _, items in
            guard !items.isEmpty else { return }
            picked = []
            Task { await store.importPicked(items) }
        }
        .fullScreenCover(isPresented: $camera) {
            CameraPicker { image in store.importCamera(image) }
                .ignoresSafeArea()
        }
    }
}

/// 还在手机上、等待送到电脑的一张灵感。
struct PendingRow: View {
    @EnvironmentObject var store: AppStore
    var row: OutboxRow
    var body: some View {
        Panel {
            Txt(row.note.isEmpty ? row.filename : row.note, bold: true)
            Txt((row.server_id.isEmpty ? "仅在手机" : "等待同步") + " · 第 \(row.meta_version) 版"
                + (row.attempts.map { $0 > 0 ? " · 已尝试 \($0) 次" : "" } ?? ""), size: 13, tone: .muted)
            if let error = row.error { Txt(error, tone: .error) }
            HStack(spacing: 8) {
                if row.server_id == store.activeId && !row.server_id.isEmpty {
                    Pill("改备注") { store.edit(row: row) }
                }
                if row.server_id.isEmpty && store.session != nil {
                    Pill("发送给当前电脑") { try await store.assign(row) }
                }
            }
        }
    }
}

/// 电脑灵感库里的一张卡片：缩略图、色板条、风格摘要、调色参数方案。
struct InspirationCard: View {
    @EnvironmentObject var store: AppStore
    var item: Inspiration
    var body: some View {
        Panel {
            Thumb(path: Paths.thumb(inspiration: item.id), height: 216, contain: true)
            if !item.palette_hex.isEmpty {
                HStack(spacing: 0) {
                    ForEach(Array(item.palette_hex.enumerated()), id: \.offset) { _, hex in
                        Rectangle().fill(Color(css: hex) ?? .clear)
                    }
                }
                .frame(height: 20)
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
            Txt(item.note.isEmpty ? item.filename : item.note, size: 17, bold: true)
            Txt(item.sentiment.label + (item.tags.isEmpty ? "" : " · " + item.tags.joined(separator: "  ")), size: 13,
                tone: .muted)
            if let summary = item.styleSummary { Txt(summary) }
            if !item.analysis.isEmpty { Txt(item.analysis, tone: .accent) }
            if let recipe = item.recipe {
                RecipeCard(recipe: recipe)
            } else {
                Txt(item.analysis.isEmpty ? "电脑还没提取出调色参数" : "分析完成后会显示调色参数", tone: .muted)
            }
            HStack(spacing: 8) {
                Pill("改备注") { store.edit(item: item) }
                if item.recipe != nil {
                    Pill("在电脑上套用这套调色", active: true, disabled: store.sending, grow: true) {
                        try await store.command(.applyInspiration(targetId: item.id, prompt: ""))
                    }
                }
            }
        }
    }
}

struct RecipeCard: View {
    @EnvironmentObject var store: AppStore
    var recipe: Recipe
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Txt("调色参数方案", bold: true)
            if let mood = recipe.mood ?? recipe.summary, !mood.isEmpty { Txt(mood, tone: .muted) }
            ForEach(recipe.rows, id: \.label) { row in
                HStack {
                    Text(row.label).foregroundStyle(store.palette.quiet)
                    Spacer()
                    Text(Recipe.format(row.value) + row.unit)
                        .fontWeight(.semibold)
                        .monospacedDigit()
                        .foregroundStyle(store.palette.fg)
                }
                .font(.system(size: 15))
            }
        }
        .padding(.vertical, 6)
    }
}

/// 系统相机拍照。
struct CameraPicker: UIViewControllerRepresentable {
    var done: (UIImage) -> Void
    @Environment(\.dismiss) private var dismiss

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }
    func updateUIViewController(_ controller: UIImagePickerController, context: Context) {}
    func makeCoordinator() -> Coordinator { Coordinator(self) }

    @MainActor
    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let parent: CameraPicker
        init(_ parent: CameraPicker) { self.parent = parent }
        func imagePickerController(_ picker: UIImagePickerController,
                                   didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            if let image = info[.originalImage] as? UIImage { parent.done(image) }
            parent.dismiss()
        }
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { parent.dismiss() }
    }
}
#endif
