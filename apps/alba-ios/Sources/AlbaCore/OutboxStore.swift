import Foundation

/// 手机上暂存的一张照片（原图字节放在应用私有目录，按 SHA-256 命名）。
public struct ImageRef: Codable, Sendable, Hashable {
    public var content_sha: String
    public var filename: String
    public var size: Int
    public var mime: String
    public init(content_sha: String, filename: String, size: Int, mime: String) {
        self.content_sha = content_sha
        self.filename = filename
        self.size = size
        self.mime = mime
    }
}

/// 待发队列的一行：一张照片 + 一版备注。与 queue.ts 的 Row 同构。
public struct OutboxRow: Codable, Sendable, Equatable, Identifiable {
    public var content_sha: String
    public var filename: String
    public var size: Int
    public var mime: String
    public var note: String
    public var tags: [String]
    public var sentiment: Sentiment
    /// 属于哪台电脑（Grant.serverKey）；空串 = 还没配对时存下的。
    public var server_id: String
    public var meta_version: Int
    public var error: String?
    public var sent: Bool?
    /// 照片已在电脑上时，这一行只改备注：值为电脑上的灵感编号。
    public var patch: String?
    /// 失败重试记录：已尝试次数与最近一次尝试时间（ISO 8601）。
    public var attempts: Int?
    public var last_try: String?

    public var id: String { key }
    public var key: String { Grant.key(server_id, content_sha, String(meta_version)) }
    public var meta: Meta { Meta(note: note, tags: tags, sentiment: sentiment) }
    public var image: ImageRef { ImageRef(content_sha: content_sha, filename: filename, size: size, mime: mime) }
}

/// 离线待发队列与待整理选图。原子写入 JSON：先把改动后的完整内容写到磁盘，写成功才换掉内存里的状态，
/// 写失败时内存和磁盘保持原样，可以原样重试。照片字节按哈希去重存放，送达且没人再用时删除。
public final class OutboxStore: @unchecked Sendable {
    public let directory: URL
    public private(set) var rows: [OutboxRow] = []
    public private(set) var drafts: [ImageRef] = []
    /// 打开时发现记录文件损坏或有异常条目：原文件已另存一份，这里是给用户看的说明（没有问题时为 nil）。
    public private(set) var recoveryNotice: String?
    static let maxBytes = 32 * 1024 * 1024
    static let queueFile = "outbox.json"
    static let draftsFile = "drafts.json"

    public init(directory: URL) throws {
        self.directory = directory
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var notes: [String] = []
        let (r, rNote) = try Self.load([OutboxRow].self, Self.queueFile, in: directory, valid: { Self.validDigest($0.content_sha) })
        let (d, dNote) = try Self.load([ImageRef].self, Self.draftsFile, in: directory, valid: { Self.validDigest($0.content_sha) })
        rows = r
        drafts = d
        if let rNote { notes.append("待发记录" + rNote) }
        if let dNote { notes.append("待整理选图" + dNote) }
        recoveryNotice = notes.isEmpty ? nil : notes.joined(separator: "；")
    }

    /// 磁盘完全不可用时的空队列：不读不建目录，之后每次保存都会如实报错。
    public init(unavailable directory: URL) {
        self.directory = directory
    }

    /// 逐条容错解码容器：单条字段类型异常（如编号为数字、null 或缺字段）时仅跳过该条，不拖垮同文件其余合法记录。
    private struct LossyElement<T: Decodable>: Decodable {
        let value: T?
        init(from decoder: Decoder) throws {
            value = try? T(from: decoder)
        }
    }

    /// 读一份记录文件。文件坏了（不是合法 JSON 数组）或含格式/照片编号异常的条目：先把原文件原样移到
    /// <名字>.corrupt.<时间>.json 留存，并将保留下来的合法条目立即原子回写到原路径（确保不操作直接重启也不丢失）；
    /// 移不走或回写失败时恢复原文件并报错，绝不静默丢数据。
    static func load<T: Codable>(_ type: [T].Type, _ name: String, in dir: URL,
                                 valid: (T) -> Bool) throws -> ([T], String?) {
        let url = dir.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else { return ([], nil) }
        let data = try? Data(contentsOf: url)
        let rawElements = data.flatMap { try? JSONDecoder().decode([LossyElement<T>?].self, from: $0) }
        let kept = rawElements?.compactMap { $0?.value }.filter(valid) ?? []
        if let rawElements, kept.count == rawElements.count { return (kept, nil) }
        let stamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "").replacingOccurrences(of: "-", with: "")
        let base = (name as NSString).deletingPathExtension
        var backup = dir.appendingPathComponent("\(base).corrupt.\(stamp).json")
        if FileManager.default.fileExists(atPath: backup.path) {
            backup = dir.appendingPathComponent("\(base).corrupt.\(stamp).\(UUID().uuidString.prefix(6)).json")
        }
        do {
            try FileManager.default.moveItem(at: url, to: backup)
        } catch {
            throw AlbaError("手机上的离线记录读不出来，也没能另存备份，请清理手机存储空间后重新打开 Alba")
        }
        guard let rawElements else {
            return ([], "文件已损坏，原文件没有被覆盖，已另存为 \(backup.lastPathComponent)")
        }
        if !kept.isEmpty {
            do {
                let enc = JSONEncoder()
                enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
                try enc.encode(kept).write(to: url, options: .atomic)
            } catch {
                // 回写失败时尽力把原文件还原，避免合法记录在下次重启后丢失
                _ = try? FileManager.default.moveItem(at: backup, to: url)
                throw AlbaError("手机上的离线记录修复保存失败，已保留原文件，请清理存储空间后重试")
            }
        }
        return (kept, "有 \(rawElements.count - kept.count) 条格式或编号异常记录，已跳过并保留其余合法记录，原文件另存为 \(backup.lastPathComponent)")
    }

    func write<T: Encodable>(_ value: T, _ name: String) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try enc.encode(value).write(to: directory.appendingPathComponent(name), options: .atomic)
    }
    /// 先写盘，写成功才提交到内存。
    func commit(rows next: [OutboxRow]) throws {
        try write(next, Self.queueFile)
        rows = next
    }
    func commit(drafts next: [ImageRef]) throws {
        try write(next, Self.draftsFile)
        drafts = next
    }

    // MARK: 照片字节

    /// 照片编号必须是 64 位小写十六进制 SHA-256，其余一律不碰文件系统。
    public static func validDigest(_ hash: String) -> Bool {
        hash.utf8.count == 64 && hash.utf8.allSatisfy { (0x30...0x39).contains($0) || (0x61...0x66).contains($0) }
    }
    func file(_ hash: String) throws -> URL {
        guard Self.validDigest(hash) else { throw AlbaError("这张照片的编号不对，请重新选图") }
        return directory.appendingPathComponent("alba-" + hash + ".bin")
    }

    /// 收下一张照片：同样的字节只存一份。
    public func persistImage(_ bytes: Data, filename: String, mime: String) throws -> ImageRef {
        if bytes.isEmpty || bytes.count > Self.maxBytes { throw AlbaError("照片是空的，或超过 32 MB") }
        let hash = SHA256Digest.hex(bytes)
        let url = try file(hash)
        if !FileManager.default.fileExists(atPath: url.path) { try bytes.write(to: url, options: .atomic) }
        return ImageRef(content_sha: hash, filename: filename, size: bytes.count, mime: mime)
    }
    public func readImage(_ ref: ImageRef) throws -> Data {
        guard let data = try? Data(contentsOf: try file(ref.content_sha)), SHA256Digest.hex(data) == ref.content_sha else {
            throw AlbaError("手机上暂存的照片已损坏，请重新选图")
        }
        return data
    }
    public func hasImage(_ ref: ImageRef) -> Bool {
        guard let url = try? file(ref.content_sha) else { return false }
        return FileManager.default.fileExists(atPath: url.path)
    }

    /// 草稿、正在编辑的照片、未送达的上传都不再用这份字节时才删除。
    public func releaseIfUnused(_ ref: ImageRef, editing: String? = nil) {
        let hash = ref.content_sha
        guard let url = try? file(hash) else { return }
        let used = drafts.contains { $0.content_sha == hash } || editing == hash
            || rows.contains { $0.sent != true && $0.patch == nil && $0.content_sha == hash }
        if !used { try? FileManager.default.removeItem(at: url) }
    }

    // MARK: 待整理选图

    public func addDraft(_ ref: ImageRef) throws {
        _ = try file(ref.content_sha)
        if drafts.contains(where: { $0.content_sha == ref.content_sha }) { return }
        try commit(drafts: drafts + [ref])
    }
    public func removeDraft(_ hash: String) throws {
        guard drafts.contains(where: { $0.content_sha == hash }) else { return }
        try commit(drafts: drafts.filter { $0.content_sha != hash })
    }

    // MARK: 待发队列

    /// 存一版备注。同一台电脑、同一张照片只保留最新一版；内容没变就什么都不做（返回 false）。
    /// 写盘失败时抛错，内存不变；原样再点一次会重新写入。
    @discardableResult
    public func enqueue(serverId: String, image: ImageRef, meta: Meta, patch: String? = nil) throws -> Bool {
        _ = try file(image.content_sha)
        let next = Self.enqueue(rows, serverId: serverId, image: image, meta: meta, patch: patch)
        if next == rows { return false }
        try commit(rows: next)
        return true
    }
    static func enqueue(_ rows: [OutboxRow], serverId: String, image: ImageRef, meta: Meta, patch: String?) -> [OutboxRow] {
        let old = rows.first { $0.server_id == serverId && $0.content_sha == image.content_sha }
        if let old, old.note == meta.note, old.sentiment == meta.sentiment, old.tags == meta.tags { return rows }
        let row = OutboxRow(content_sha: image.content_sha, filename: image.filename, size: image.size, mime: image.mime,
                            note: meta.note, tags: meta.tags, sentiment: meta.sentiment, server_id: serverId,
                            meta_version: (old?.meta_version ?? 0) + 1, patch: patch)
        return rows.filter { $0 != old } + [row]
    }

    /// 记下送达结果。电脑对旧版本的回答不能确认已被替换的新版本（按键精确匹配）。
    public func settle(_ row: OutboxRow, error: String? = nil, at time: Date = Date()) throws {
        try commit(rows: Self.settle(rows, row, error: error, at: time))
    }
    static func settle(_ rows: [OutboxRow], _ item: OutboxRow, error: String?, at time: Date) -> [OutboxRow] {
        rows.map { r in
            guard r.key == item.key else { return r }
            var s = r
            s.sent = error == nil
            s.error = error
            s.attempts = (r.attempts ?? 0) + 1
            s.last_try = ISO8601DateFormatter().string(from: time)
            return s
        }
    }

    /// 某台电脑还没送达的行。
    public func pending(for serverId: String) -> [OutboxRow] {
        rows.filter { $0.server_id == serverId && $0.sent != true }
    }
    /// 配对前存下的（不属于任何电脑）。
    public var unassigned: [OutboxRow] { pending(for: "") }

    /// 同一台电脑重新配对后（名称和地址没变、编号变了），上次留下的未送达灵感。
    public func recoverable(for grant: Grant?) -> [OutboxRow] {
        guard let grant else { return [] }
        return rows.filter { r in
            guard !r.server_id.isEmpty, r.sent != true, r.server_id != grant.serverKey else { return false }
            let p = Grant.parts(of: r.server_id)
            return p.count == 3 && p[0] == grant.base && p[1] == grant.serverName
        }
    }

    /// 把一行改派给当前电脑（配对前存下的，或上次配对留下的）。
    public func assign(_ row: OutboxRow, to grant: Grant) throws {
        if !row.server_id.isEmpty, !recoverable(for: grant).contains(row) { throw AlbaError("请先重新配对原电脑") }
        if pending(for: grant.serverKey).contains(where: { $0.content_sha == row.content_sha }) {
            throw AlbaError("这张照片有修改正在同步，完成后再恢复")
        }
        try commit(rows: Self.enqueue(rows.filter { $0.key != row.key }, serverId: grant.serverKey, image: row.image,
                                      meta: row.meta, patch: row.patch))
    }

    /// 已送达的行只留最近 200 条，免得文件越写越大。
    public func compact() throws {
        let sent = rows.filter { $0.sent == true }
        guard sent.count > 200 else { return }
        let drop = Set(sent.prefix(sent.count - 200).map(\.key))
        try commit(rows: rows.filter { !drop.contains($0.key) })
    }
}
