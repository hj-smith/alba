#if canImport(UIKit)
import AlbaCore
import Foundation
import PhotosUI
import SwiftUI
import UIKit

enum Tab: Int, CaseIterable {
    case inspiration, studio, devices
    var title: String { ["灵感", "审片", "设备"][rawValue] }
    var heading: String { ["灵感库", "沙发审片", "设备与设置"][rawValue] }
    var symbol: String { ["photo.on.rectangle.angled", "eye", "desktopcomputer"][rawValue] }
}

/// 正在编辑的灵感：本机照片（新图或待发），或电脑上已有的灵感（patch = 电脑上的编号）。
struct Editing: Equatable {
    var image: ImageRef
    var patch: String?
    var owner: String
}

/// 全应用唯一的状态与动作，逻辑逐条对齐 alba-mobile-nsh/src/state.ts。
@MainActor
final class AppStore: ObservableObject {
    @Published var section: Tab = .inspiration
    @Published var day: Bool = UserDefaults.standard.bool(forKey: "day")
    @Published var notice = ""
    @Published var failure = ""
    @Published var networkError = ""
    @Published var session: Session?
    @Published var online = false
    @Published var address = ""
    @Published var code = ""
    @Published var busy = false
    @Published var library: [Inspiration] = []
    @Published var photos: [Photo] = []
    @Published var selected: String?
    @Published var jobs: [Receipt] = []
    @Published var editing: Editing?
    @Published var note = ""
    @Published var tags = ""
    @Published var preference: Sentiment = .like
    @Published var reviewing = false
    @Published var sending = false
    @Published var preview: UIImage?
    @Published var thumbEpoch = 0
    /// 离线队列每次改动后加一，让界面重读。
    @Published private(set) var outboxVersion = 0

    let outbox: OutboxStore
    private let thumbs = NSCache<NSString, UIImage>()

    init() {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        let dir = support.appendingPathComponent("Outbox", isDirectory: true)
        var problem: String?
        do {
            outbox = try OutboxStore(directory: dir)
        } catch {
            // 应用目录建不了或记录无法安全读出：本次先用临时空间，不闪退，原记录不动
            let temp = FileManager.default.temporaryDirectory.appendingPathComponent("AlbaOutbox-" + UUID().uuidString)
            outbox = (try? OutboxStore(directory: temp)) ?? OutboxStore(unavailable: temp)
            problem = ((error as? AlbaError)?.message ?? "手机上的离线记录暂时打不开")
                + "。本次选的照片先放在临时空间，退出后可能丢失，请清理手机存储空间后重新打开 Alba"
        }
        session = KeychainVault.load()
        address = session?.base ?? ""
        thumbs.countLimit = 160
        if let problem { failure = problem } else if let note = outbox.recoveryNotice { failure = note }
        showDraft()
    }

    var palette: Palette { day ? .day : .night }
    var activeId: String { session?.serverKey ?? "" }
    var pending: [OutboxRow] { _ = outboxVersion; return outbox.pending(for: activeId) }
    var unassigned: [OutboxRow] { _ = outboxVersion; return session == nil ? [] : outbox.unassigned }
    var drafts: [ImageRef] { _ = outboxVersion; return outbox.drafts }
    var recoverable: [OutboxRow] { _ = outboxVersion; return outbox.recoverable(for: session?.grant) }
    var photo: Photo? { photos.first { $0.id == selected } }
    var client: SyncClient? { session.map(SyncClient.init) }

    // MARK: 通用

    func goto(_ tab: Tab) {
        section = tab
        selected = nil
        notice = ""
        Haptic.selection()
    }
    func describe(_ error: Error) -> String { (error as? AlbaError)?.message ?? error.localizedDescription }
    func report(_ error: Error) {
        failure = describe(error)
        Haptic.failure()
    }
    func run(_ op: @escaping () async throws -> Void) {
        failure = ""
        notice = ""
        Task {
            do { try await op() } catch { report(error) }
        }
    }
    func toggleDay() {
        day.toggle()
        UserDefaults.standard.set(day, forKey: "day")
    }
    private func touchOutbox() { outboxVersion += 1 }

    // MARK: 配对

    func pair() async throws {
        if busy { return }
        busy = true
        defer { busy = false }
        let base = try HostPolicy.normalize(address)
        let s = try await SyncClient.exchange(base: base, code: code.trimmingCharacters(in: .whitespaces))
        try KeychainVault.save(s)
        session = s
        address = s.base
        code = ""
        notice = "已连接 " + s.serverName
        Haptic.success()
        await sync(full: true)
    }

    func unpair() {
        if busy { return }
        do {
            try KeychainVault.delete()
        } catch {
            report(error)
            return
        }
        session = nil
        online = false
        library = []
        photos = []
        selected = nil
        jobs = []
        networkError = ""
        code = ""
        thumbs.removeAllObjects()
        thumbEpoch += 1
        if editing != nil { closeEdit() }
        notice = "已解除配对。还没发出的照片仍留在手机上，重新连接原来的电脑后可以继续发送。"
    }

    func check() async throws {
        if let s = session {
            do {
                try await SyncClient(s).ping(expecting: s.grant)
            } catch {
                online = false
                throw error
            }
            guard session == s else { return }
            online = true
            networkError = ""
            notice = s.serverName + " · 连接正常"
        } else {
            let h = try await SyncClient(base: try HostPolicy.normalize(address)).probe()
            notice = h.serverName + " · 已找到电脑，输入配对码即可连接"
        }
    }

    // MARK: 同步

    private var syncing = false
    private var refreshAgain = false
    private var ticks = 0

    func sync(full: Bool = false) async {
        guard let s = session else { return }
        if syncing {
            refreshAgain = refreshAgain || full
            return
        }
        syncing = true
        defer {
            syncing = false
            if refreshAgain {
                refreshAgain = false
                Task { await sync(full: true) }
            }
        }
        let client = SyncClient(s)
        do {
            let rows = outbox.pending(for: s.serverKey)
            if full || !online || !rows.isEmpty {
                try await client.ping(expecting: s.grant)
                guard session == s else { return }
                online = true
            }
            for row in rows {
                guard session == s, outbox.pending(for: s.serverKey).contains(where: { $0.key == row.key }) else { continue }
                do {
                    let ack = try await client.deliver(row, session: s, store: outbox)
                    try? outbox.settle(row)
                    touchOutbox()
                    if session == s {
                        library = [ack] + library.filter { $0.id != ack.id }
                        let waiting = ack.analysis
                        if ack.deduplicated == true, row.patch == nil, ack.meta != row.meta {
                            notice = "这张照片电脑上已经有了，保留了电脑上的备注和标签；修改已有备注需在电脑端「连接手机」中开启完整权限"
                        } else if !waiting.isEmpty {
                            notice = (row.note.isEmpty ? row.filename : row.note) + " · " + waiting
                        }
                    }
                } catch {
                    try? outbox.settle(row, error: describe(error))
                    touchOutbox()
                    continue
                }
                if row.patch == nil {
                    outbox.releaseIfUnused(row.image, editing: editing?.image.content_sha)
                }
            }
            try? outbox.compact()
            guard session == s else { return }
            let before = jobs
            let commands = try await client.commands()
            guard session == s else { return }
            if jobs == before {
                let next = Receipt.reconcile(previous: before, incoming: commands)
                announceFinished(before: before, after: next)
                jobs = next
            }
            ticks += 1
            if full || !rows.isEmpty || ticks % 4 == 0 {
                let stamp = photos
                async let items = client.library()
                async let images = client.photos()
                let (newItems, newPhotos) = try await (items, images)
                guard session == s else { return }
                library = Inspiration.carryAnalysis(previous: library, incoming: newItems)
                if photos == stamp && !reviewing {
                    photos = Photo.keepNewerReview(local: photos, incoming: newPhotos)
                    if let sel = selected, !photos.contains(where: { $0.id == sel }) { selected = nil }
                }
            }
            networkError = ""
            online = true
        } catch {
            if session == s {
                online = false
                networkError = "同步失败 · " + describe(error)
            }
        }
    }

    /// 修图任务从进行中变成结束时，顶部提示一句。
    private func announceFinished(before: [Receipt], after: [Receipt]) {
        for job in after where job.isTerminal {
            if let old = before.first(where: { $0.id == job.id }), !old.isTerminal {
                notice = job.kindLabel + " · " + job.statusText
                if job.isFailure { Haptic.failure() } else { Haptic.success() }
            }
        }
    }

    /// 下拉刷新：缩略图也重新取。
    func refresh() async {
        thumbs.removeAllObjects()
        thumbEpoch += 1
        await sync(full: true)
    }

    /// 缩略图缓存按“哪台电脑的哪次配对”隔离；请求回来时若已解绑或换了电脑，结果直接丢弃。
    func thumbnail(_ path: String) async throws -> UIImage {
        guard let s = session else { throw AlbaError("配对电脑后才能看到照片") }
        let key = (s.serverKey + "|" + path) as NSString
        if let hit = thumbs.object(forKey: key) { return hit }
        let data = try await SyncClient(s).thumb(path)
        guard session == s, !Task.isCancelled else { throw CancellationError() }
        guard let image = UIImage(data: data) else { throw AlbaError("这张预览图打不开") }
        thumbs.setObject(image, forKey: key)
        return image
    }

    // MARK: 修图与审片

    func command(_ cmd: StudioCommand) async throws {
        guard let s = session else { throw AlbaError("请先到“设备”页配对电脑") }
        if sending { return }
        sending = true
        defer { sending = false }
        do {
            let ack = try await SyncClient(s).send(cmd)
            guard session == s else { return }
            jobs = [ack] + jobs.filter { $0.id != ack.id }
            goto(.studio)
            notice = "电脑已收到 · 可在下方查看进度"
            Haptic.success()
        } catch {
            throw AlbaError(describe(error) + " · 为避免重复修图，不会自动重发，请先看看任务列表里是否已经有这项任务")
        }
    }

    /// 只把这次改的星级或留用/淘汰发给电脑，附带本机看到的修订号。
    func review(rating: Int? = nil, flag: Int? = nil) async throws {
        guard let s = session, let old = photo, !reviewing, rating != nil || flag != nil else { return }
        var next = old
        if let rating { next.rating = rating }
        if let flag { next.flag = flag }
        func replace(_ p: Photo) {
            if session == s { photos = photos.map { $0.id == old.id ? p : $0 } }
        }
        reviewing = true
        replace(next)
        Haptic.selection()
        defer { reviewing = false }
        let client = SyncClient(s)
        do {
            let ack = try await client.review(entryId: old.id, rating: rating, flag: flag,
                                              expectedRevision: old.revision)
            if ack.id != old.id { throw AlbaError("电脑返回了另一张照片") }
            replace(ack)
        } catch let conflict as ReviewConflict {
            // 电脑上有更晚的改动：以电脑为准。确认拿到电脑上的最新状态后才这样告诉用户
            if let latest = conflict.latest, latest.id == old.id {
                replace(latest)
                throw AlbaError(ReviewConflict.kept, status: 409)
            }
            let fresh: [Photo]
            do {
                fresh = try await client.photos()
            } catch {
                replace(old)
                throw AlbaError(ReviewConflict.refreshFailed, status: 409)
            }
            guard session == s else { return }
            photos = fresh
            if let sel = selected, !fresh.contains(where: { $0.id == sel }) { selected = nil }
            throw AlbaError(ReviewConflict.kept, status: 409)
        } catch {
            replace(old)
            throw AlbaError("没保存成功，已恢复原来的星级和标记 · " + describe(error))
        }
    }

    // MARK: 灵感：选图、编辑、存入队列

    var currentDraft: ImageRef? { editing?.image ?? drafts.first }

    private var previewLoad: Task<Void, Never>?

    /// 读暂存照片（含哈希核对）放到后台，读完仍是同一张时才显示。
    func showDraft() {
        previewLoad?.cancel()
        preview = nil
        guard let d = currentDraft, editing?.patch == nil else { return }
        let outbox = outbox
        previewLoad = Task {
            let data = await Task.detached(priority: .userInitiated) { try? outbox.readImage(d) }.value
            guard !Task.isCancelled, currentDraft == d, editing?.patch == nil, let data else { return }
            preview = UIImage(data: data)
        }
    }

    /// 收下一张照片：哈希与写文件在后台做，只把登记草稿留在主线程。
    func receive(_ bytes: Data, filename: String, mime: String) async throws {
        let outbox = outbox
        let ref = try await Task.detached(priority: .userInitiated) {
            try outbox.persistImage(bytes, filename: filename, mime: mime)
        }.value
        try outbox.addDraft(ref)
        touchOutbox()
        goto(.inspiration)
        showDraft()
    }

    func importPicked(_ items: [PhotosPickerItem]) async {
        var errors: [String] = []
        let stamp = ImageTools.stamp()
        for (i, item) in items.enumerated() {
            do {
                guard let raw = try await item.loadTransferable(type: Data.self) else {
                    throw AlbaError("有一张照片读不出来，请换一张")
                }
                let jpeg = try await Task.detached(priority: .userInitiated) { try ImageTools.jpeg(raw) }.value
                try await receive(jpeg, filename: "IMG_\(stamp)_\(i + 1).jpg", mime: "image/jpeg")
            } catch {
                errors.append(describe(error))
            }
        }
        if !errors.isEmpty { failure = errors.joined(separator: " · ") }
    }

    /// 相机照片的缩放重绘与 JPEG 压缩在后台做，不卡界面。
    func importCamera(_ image: UIImage) {
        let shot = Shot(image: image)
        let name = "IMG_\(ImageTools.stamp()).jpg"
        Task {
            do {
                let jpeg = await Task.detached(priority: .userInitiated) { ImageTools.jpeg(shot.image) }.value
                guard let jpeg else { throw AlbaError("相机没能保存这张照片，请再拍一次") }
                try await receive(jpeg, filename: name, mime: "image/jpeg")
            } catch {
                report(error)
            }
        }
    }

    func edit(row: OutboxRow) {
        editing = Editing(image: row.image, patch: row.patch, owner: activeId)
        note = row.note
        tags = row.tags.joined(separator: "，")
        preference = row.sentiment
        showDraft()
    }

    func edit(item: Inspiration) {
        if let row = pending.first(where: { $0.content_sha == item.sha256 }) { return edit(row: row) }
        editing = Editing(image: ImageRef(content_sha: item.sha256, filename: item.filename, size: 0, mime: ""),
                          patch: item.id, owner: activeId)
        note = item.note
        tags = item.tags.joined(separator: "，")
        preference = item.sentiment
        showDraft()
    }

    func closeEdit() {
        editing = nil
        note = ""
        tags = ""
        preference = .like
        showDraft()
    }

    func saveDraft() async throws {
        if busy { return }
        guard let img = currentDraft else { throw AlbaError("请先挑选一张照片") }
        let edit = editing
        let owner = edit?.owner ?? activeId
        let meta = Meta(note: note.trimmingCharacters(in: .whitespacesAndNewlines), tags: Meta.splitTags(tags),
                        sentiment: preference)
        busy = true
        defer { busy = false }
        try outbox.enqueue(serverId: owner, image: img, meta: meta, patch: edit?.patch)
        if edit == nil { try outbox.removeDraft(img.content_sha) }
        touchOutbox()
        closeEdit()
        if edit?.patch == nil { outbox.releaseIfUnused(img) }
        notice = owner.isEmpty ? "已保存到手机，配对后可发送" : "已保存 · 联网后自动同步"
        Haptic.success()
        Task { await sync(full: true) }
    }

    func skip() throws {
        guard let img = drafts.first else { return }
        try outbox.removeDraft(img.content_sha)
        touchOutbox()
        closeEdit()
        outbox.releaseIfUnused(img)
    }

    func assign(_ row: OutboxRow) async throws {
        guard let grant = session?.grant else { throw AlbaError("请先重新配对原电脑") }
        try outbox.assign(row, to: grant)
        touchOutbox()
        await sync(full: true)
    }
}

/// 相机交来的照片只在后台读一次，不会同时被两处改动。
struct Shot: @unchecked Sendable { let image: UIImage }

/// 照片统一转成 JPEG（HEIC 等格式电脑端不一定认），长边不超过 2560。
enum ImageTools {
    static func jpeg(_ data: Data) throws -> Data {
        guard let image = UIImage(data: data), let out = jpeg(image) else {
            throw AlbaError("有一张照片的格式手机读不出来，请换一张")
        }
        return out
    }
    static func jpeg(_ image: UIImage) -> Data? {
        let side = max(image.size.width, image.size.height)
        let scale = side > 2560 ? 2560 / side : 1
        let size = CGSize(width: (image.size.width * scale).rounded(), height: (image.size.height * scale).rounded())
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let drawn = UIGraphicsImageRenderer(size: size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }
        return drawn.jpegData(compressionQuality: 0.9)
    }
    static func stamp() -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd_HHmmss"
        return f.string(from: Date())
    }
}
#endif
