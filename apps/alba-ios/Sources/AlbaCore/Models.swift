import Foundation

// 字段名与 crates/alba-sync（server.rs / store.rs）的 JSON 一致，逐条对齐 alba-mobile-nsh/src/protocol.ts。

/// 任意 JSON 值：用来读批量任务回执里名字不固定的计数字段。
public enum JSONValue: Decodable, Sendable, Equatable {
    case string(String), number(Double), bool(Bool), object([String: JSONValue]), array([JSONValue]), null

    public init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let v = try? c.decode(String.self) { self = .string(v) }
        else if let v = try? c.decode(Double.self) { self = .number(v) }
        else if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode([String: JSONValue].self) { self = .object(v) }
        else { self = .array(try c.decode([JSONValue].self)) }
    }
    public var string: String? { if case .string(let s) = self { s } else { nil } }
    /// 同 JS 的 Number(v)：数字原样，非空数字字符串转换。
    var number: Double? {
        switch self {
        case .number(let d): return d.isFinite ? d : nil
        case .string(let s):
            let t = s.trimmingCharacters(in: .whitespaces)
            guard !t.isEmpty, let d = Double(t), d.isFinite else { return nil }
            return d
        default: return nil
        }
    }
}

/// 已配对电脑的连接信息（不含凭证）。
public struct Grant: Codable, Sendable, Equatable {
    public var base: String
    public var serverName: String
    public var deviceId: String
    public var protocolVersion: String
    public init(base: String, serverName: String, deviceId: String, protocolVersion: String) {
        self.base = base
        self.serverName = serverName
        self.deviceId = deviceId
        self.protocolVersion = protocolVersion
    }
    /// 离线队列用来区分“哪台电脑”的键：与 queue.ts 的 serverId 相同，JSON 数组 [base, serverName, deviceId]。
    public var serverKey: String { Grant.key(base, serverName, deviceId) }
    static func key(_ parts: String...) -> String {
        let enc = JSONEncoder()
        enc.outputFormatting = [.withoutEscapingSlashes]
        return String(decoding: (try? enc.encode(parts)) ?? Data(), as: UTF8.self)
    }
    /// 拆回 [base, serverName, deviceId]。
    public static func parts(of key: String) -> [String] {
        (try? JSONDecoder().decode([String].self, from: Data(key.utf8))) ?? []
    }
}

/// 已配对、可直接访问电脑的会话（含凭证，只放钥匙串）。
public struct Session: Codable, Sendable, Equatable {
    public var grant: Grant
    public var token: String
    public init(grant: Grant, token: String) {
        self.grant = grant
        self.token = token
    }
    public var base: String { grant.base }
    public var serverName: String { grant.serverName }
    public var deviceId: String { grant.deviceId }
    public var serverKey: String { grant.serverKey }
}

public enum Sentiment: String, Codable, Sendable, CaseIterable {
    case like, dislike, reference_only, love
    public init(from decoder: Decoder) throws {
        self = Sentiment(rawValue: try decoder.singleValueContainer().decode(String.self)) ?? .reference_only
    }
    public var label: String {
        switch self {
        case .dislike: "避雷"
        case .reference_only: "参考"
        case .like, .love: "喜欢"
        }
    }
}

public struct Meta: Codable, Sendable, Equatable {
    public var note: String
    public var tags: [String]
    public var sentiment: Sentiment
    public init(note: String, tags: [String], sentiment: Sentiment) {
        self.note = note
        self.tags = tags
        self.sentiment = sentiment
    }
    /// 标签输入：逗号、顿号、空格都算分隔，去重保序。
    public static func splitTags(_ text: String) -> [String] {
        var seen = Set<String>()
        return text.split(whereSeparator: { ",，、".contains($0) || $0.isWhitespace })
            .map(String.init)
            .filter { seen.insert($0).inserted }
    }
}

/// 电脑从参考图反推出的调色参数方案。
public struct Recipe: Decodable, Sendable, Equatable {
    public var exposure_ev, contrast, highlights, shadows, temperature_k, vibrance, saturation: Double?
    public var mood, summary: String?

    enum K: String, CodingKey {
        case exposure_ev, contrast, highlights, shadows, temperature_k, vibrance, saturation, mood, summary
    }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: K.self)
        func num(_ k: K) -> Double? { (try? c.decodeIfPresent(Double.self, forKey: k)).flatMap { $0 } }
        func text(_ k: K) -> String? { (try? c.decodeIfPresent(String.self, forKey: k)).flatMap { $0 } }
        exposure_ev = num(.exposure_ev)
        contrast = num(.contrast)
        highlights = num(.highlights)
        shadows = num(.shadows)
        temperature_k = num(.temperature_k)
        vibrance = num(.vibrance)
        saturation = num(.saturation)
        mood = text(.mood)
        summary = text(.summary)
    }
    /// 显示顺序与 Inspiration.tsx 的 knobs 一致：名称、数值、单位。
    public var rows: [(label: String, value: Double, unit: String)] {
        let all: [(String, Double?, String)] = [
            ("曝光", exposure_ev, " EV"), ("反差", contrast, ""), ("高光", highlights, ""),
            ("阴影", shadows, ""), ("饱和度", saturation, ""), ("色温", temperature_k, " K"),
            ("自然饱和度", vibrance, ""),
        ]
        return all.compactMap { label, value, unit in
            guard let value, value.isFinite else { return nil }
            return (label, value, unit)
        }
    }
    /// 同 JS 的 Number(x.toFixed(2))：最多两位小数，去掉多余的 0。
    /// 不是有限数或大到不像调色参数（超过 10^15）时显示“—”，不会因为一条异常数据闪退。
    public static func format(_ v: Double) -> String {
        guard v.isFinite, abs(v) <= 1e15 else { return "—" }
        let r = (v * 100).rounded() / 100
        if r == r.rounded() { return String(Int(r)) }
        var s = String(format: "%.2f", r)
        while s.hasSuffix("0") { s.removeLast() }
        return s
    }
}

/// 三种写法都认：extra.reversed_recipe / reversed_recipe / reversedRecipe；不是对象就当没有。
struct RecipeCarrier: Decodable {
    var value: Recipe?
    enum K: String, CodingKey { case extra, reversed_recipe, reversedRecipe }
    struct Extra: Decodable {
        var reversed_recipe: Recipe?
        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: K.self)
            reversed_recipe = (try? c.decodeIfPresent(Recipe.self, forKey: .reversed_recipe)).flatMap { $0 }
        }
    }
    init(from decoder: Decoder) throws {
        guard let c = try? decoder.container(keyedBy: K.self) else { return }
        let extra = (try? c.decodeIfPresent(Extra.self, forKey: .extra)).flatMap { $0 }
        value = extra?.reversed_recipe
            ?? (try? c.decodeIfPresent(Recipe.self, forKey: .reversed_recipe)).flatMap { $0 }
            ?? (try? c.decodeIfPresent(Recipe.self, forKey: .reversedRecipe)).flatMap { $0 }
    }
}

public struct StyleCard: Decodable, Sendable, Equatable {
    public var summary: String?
    public var analyzer: String?
    public var recipe: Recipe?
    enum K: String, CodingKey { case summary, analyzer }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: K.self)
        summary = (try? c.decodeIfPresent(String.self, forKey: .summary)).flatMap { $0 }
        analyzer = (try? c.decodeIfPresent(String.self, forKey: .analyzer)).flatMap { $0 }
        recipe = try RecipeCarrier(from: decoder).value
    }
}

/// 电脑灵感库里的一条灵感（上传回执也是这个形状，多带分析排队字段）。
public struct Inspiration: Decodable, Sendable, Identifiable, Equatable {
    public var id: String
    public var sha256: String
    public var filename: String
    public var note: String
    public var tags: [String]
    public var sentiment: Sentiment
    public var palette_hex: [String]
    public var style_card: StyleCard?
    public var styleCard: StyleCard?
    public var ownRecipe: Recipe?
    public var deduplicated: Bool?
    public var llm_analysis_queued: Bool?
    /// 已送达电脑，但电脑当前没有接入大模型分析，接上后才会分析。
    public var llm_analysis_deferred: Bool?

    enum K: String, CodingKey {
        case id, sha256, filename, note, tags, sentiment, palette_hex, style_card, styleCard
        case deduplicated, llm_analysis_queued, llm_analysis_deferred
    }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: K.self)
        id = try c.decode(String.self, forKey: .id)
        sha256 = try c.decodeIfPresent(String.self, forKey: .sha256) ?? ""
        filename = try c.decodeIfPresent(String.self, forKey: .filename) ?? ""
        note = try c.decodeIfPresent(String.self, forKey: .note) ?? ""
        tags = try c.decodeIfPresent([String].self, forKey: .tags) ?? []
        sentiment = try c.decodeIfPresent(Sentiment.self, forKey: .sentiment) ?? .reference_only
        palette_hex = try c.decodeIfPresent([String].self, forKey: .palette_hex) ?? []
        style_card = (try? c.decodeIfPresent(StyleCard.self, forKey: .style_card)).flatMap { $0 }
        styleCard = (try? c.decodeIfPresent(StyleCard.self, forKey: .styleCard)).flatMap { $0 }
        ownRecipe = try RecipeCarrier(from: decoder).value
        deduplicated = try c.decodeIfPresent(Bool.self, forKey: .deduplicated)
        llm_analysis_queued = try c.decodeIfPresent(Bool.self, forKey: .llm_analysis_queued)
        llm_analysis_deferred = try c.decodeIfPresent(Bool.self, forKey: .llm_analysis_deferred)
    }

    /// 查找顺序同 protocol.ts recipe()：style_card → styleCard → 灵感本身。
    public var recipe: Recipe? { style_card?.recipe ?? styleCard?.recipe ?? ownRecipe }
    public var styleSummary: String? {
        let s = style_card?.summary ?? styleCard?.summary
        return s?.isEmpty == false ? s : nil
    }
    /// 分析进度。已有风格卡或配方即视为分析完成，不再显示等待。
    public var analysis: String {
        if styleSummary != nil || recipe != nil { return "" }
        if llm_analysis_deferred == true { return "已送达电脑，等待大模型分析" }
        if llm_analysis_queued == true { return "已送达电脑，大模型分析排队中" }
        return ""
    }
    public var meta: Meta { Meta(note: note, tags: tags, sentiment: sentiment) }

    /// 列表刷新时 GET 不带回执字段，沿用上次回执里的分析进度，直到电脑返回风格卡。
    public static func carryAnalysis(previous: [Inspiration], incoming: [Inspiration]) -> [Inspiration] {
        incoming.map { next in
            guard let old = previous.first(where: { $0.id == next.id }),
                next.llm_analysis_deferred == nil, next.llm_analysis_queued == nil,
                old.llm_analysis_deferred == true || old.llm_analysis_queued == true
            else { return next }
            var carried = next
            carried.llm_analysis_deferred = old.llm_analysis_deferred
            carried.llm_analysis_queued = old.llm_analysis_queued
            return carried
        }
    }
}

/// 电脑最近导出的成片。
public struct Photo: Codable, Sendable, Identifiable, Equatable, Hashable {
    public var id: String
    public var filename: String
    public var rating: Int
    /// 1 留用，0 未标，-1 淘汰
    public var flag: Int
    public var recipe_label: String?
    public var finished_at: String
    /// 服务端每次合并审片改动递增的修订号（旧服务端没有此字段）。
    public var revision: Int?

    public init(id: String, filename: String, rating: Int, flag: Int, recipe_label: String? = nil,
                finished_at: String = "", revision: Int? = nil) {
        self.id = id
        self.filename = filename
        self.rating = rating
        self.flag = flag
        self.recipe_label = recipe_label
        self.finished_at = finished_at
        self.revision = revision
    }
    enum K: String, CodingKey { case id, filename, rating, flag, recipe_label, finished_at, revision }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: K.self)
        id = try c.decode(String.self, forKey: .id)
        filename = try c.decodeIfPresent(String.self, forKey: .filename) ?? ""
        rating = try c.decodeIfPresent(Int.self, forKey: .rating) ?? 0
        flag = try c.decodeIfPresent(Int.self, forKey: .flag) ?? 0
        recipe_label = try c.decodeIfPresent(String.self, forKey: .recipe_label)
        finished_at = try c.decodeIfPresent(String.self, forKey: .finished_at) ?? ""
        revision = try? c.decodeIfPresent(Int.self, forKey: .revision)
    }

    public var marks: String {
        let r = max(0, min(5, rating))
        return String(repeating: "★", count: r) + String(repeating: "☆", count: 5 - r)
            + (flag == 1 ? "  留用" : flag == -1 ? "  淘汰" : "")
    }

    /// 刷新成片列表时，不让修订号更旧的服务端快照覆盖本机已确认的更新审片。
    public static func keepNewerReview(local: [Photo], incoming: [Photo]) -> [Photo] {
        incoming.map { next in
            guard let mine = local.first(where: { $0.id == next.id }),
                let a = mine.revision, let b = next.revision, a > b
            else { return next }
            var kept = next
            kept.rating = mine.rating
            kept.flag = mine.flag
            kept.revision = mine.revision
            return kept
        }
    }
}

/// 批量精修的四种风格。
public enum Persona: String, CaseIterable, Sendable {
    case commercial, filmArt = "film-art", editorial, sandbox
    public var label: String {
        switch self {
        case .commercial: "通透交付"
        case .filmArt: "胶片艺术"
        case .editorial: "高对比纪实"
        case .sandbox: "大胆尝试"
        }
    }
}

/// 发给电脑的修图指令。
public enum StudioCommand: Encodable, Sendable, Equatable {
    case redevelop(targetId: String, prompt: String)
    case applyInspiration(targetId: String, prompt: String)
    case heteroBatch(persona: Persona, diversity: Double)

    enum K: String, CodingKey { case command, targetId, prompt, persona, diversity }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: K.self)
        switch self {
        case .redevelop(let id, let prompt), .applyInspiration(let id, let prompt):
            try c.encode(self.name, forKey: .command)
            try c.encode(id, forKey: .targetId)
            try c.encode(prompt, forKey: .prompt)
        case .heteroBatch(let persona, let diversity):
            try c.encode("hetero_batch", forKey: .command)
            try c.encode(persona.rawValue, forKey: .persona)
            try c.encode(diversity, forKey: .diversity)
        }
    }
    public var name: String {
        switch self {
        case .redevelop: "redevelop"
        case .applyInspiration: "apply_inspiration"
        case .heteroBatch: "hetero_batch"
        }
    }
}

/// 电脑上修图任务的回执。
public struct Receipt: Decodable, Sendable, Identifiable, Equatable {
    public var id: String
    public var command: String
    public var status: String
    public var resultSummary: String?
    public var prompt: String?
    public var updatedAt: String
    /// 整条回执原样保留，用来找各种写法的计数字段。
    public var raw: [String: JSONValue]

    public init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode([String: JSONValue].self)
        func text(_ keys: String...) -> String? { keys.lazy.compactMap { raw[$0]?.string }.first }
        guard let id = text("id") else { throw AlbaError("电脑返回的任务记录缺少编号") }
        self.id = id
        command = text("command") ?? ""
        status = text("status") ?? ""
        resultSummary = text("resultSummary", "result_summary")
        prompt = text("prompt")
        updatedAt = text("updatedAt", "updated_at") ?? ""
        self.raw = raw
    }

    public static let terminal: Set<String> = ["done", "failed", "partial_failed", "cancelled"]
    public var isTerminal: Bool { Receipt.terminal.contains(status) }
    public var isFailure: Bool { status == "failed" || status == "partial_failed" }

    public struct Counts: Equatable, Sendable {
        public var ok, failed, skipped, total: Double?
    }
    /// 批量任务的成功、失败、总数，兼容 camelCase、snake_case 与桌面批修字段。
    public var counts: Counts {
        let extra: [String: JSONValue] = if case .object(let o)? = raw["extra"] { o } else { [:] }
        func pick(_ keys: [String]) -> Double? {
            for src in [raw, extra] {
                for k in keys { if let v = src[k]?.number { return v } }
            }
            return nil
        }
        return Counts(
            ok: pick(["succeededCount", "succeeded_count", "succeeded", "completedPhotos", "completed_photos",
                      "doneCount", "done_count"]),
            failed: pick(["failedCount", "failed_count", "failed", "failedPhotos", "failed_photos"]),
            skipped: pick(["skippedCount", "skipped_count", "skipped"]),
            total: pick(["totalCount", "total_count", "total", "totalPhotos", "total_photos"]))
    }

    public var kindLabel: String {
        switch command {
        case "apply_inspiration": "套用灵感"
        case "redevelop": "单张高清重算"
        case "hetero_batch": "智能批量精修"
        default: "修图任务"
        }
    }

    public var statusText: String {
        let labels = ["queued": "排队中", "running": "执行中", "paused": "已暂停", "done": "已完成",
                      "failed": "失败", "partial_failed": "部分失败", "cancelled": "已取消"]
        var text = labels[status] ?? "状态待电脑确认"
        if status == "partial_failed" {
            let n = counts
            func num(_ d: Double) -> String { Receipt.count(d) }
            var parts: [String] = []
            if let v = n.ok { parts.append("成功 " + num(v)) }
            if let v = n.failed { parts.append("失败 " + num(v)) }
            if let v = n.skipped, v != 0 { parts.append("跳过 " + num(v)) }
            if let v = n.total { parts.append("共 " + num(v)) }
            text += parts.isEmpty ? " · 部分照片未处理，请在电脑查看明细" : " · " + parts.joined(separator: " / ")
        }
        if let s = resultSummary, !s.isEmpty { return text + " · " + s }
        return status == "failed" ? text + " · 电脑未返回原因" : text
    }

    /// 计数显示：整数照写，小数保留原样；不是有限数或超过 10^15 时显示“—”。
    public static func count(_ d: Double) -> String {
        guard d.isFinite, abs(d) <= 1e15 else { return "—" }
        return d == d.rounded() ? String(Int(d)) : String(d)
    }

    /// 电脑重启会把执行中的任务改回排队；已结束的回执保持结束状态。
    public static func reconcile(previous: [Receipt], incoming: [Receipt]) -> [Receipt] {
        incoming.map { next in
            if let old = previous.first(where: { $0.id == next.id }), old.isTerminal, next.status != old.status {
                return old
            }
            return next
        }
    }
}

/// 电脑端 /api/health 的回答。
public struct Health: Decodable, Sendable {
    public var ok: Bool
    public var app: String
    public var serverName: String
    public var protocolVersion: String
    public var version: String?
}
