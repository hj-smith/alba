import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// 电脑端同步接口路径（crates/alba-sync/src/server.rs）。
public enum Paths {
    public static let health = "/api/health"
    public static let exchange = "/api/device-pair/exchange"
    public static let ping = "/api/device-pair/ping"
    public static let ingest = "/api/inspirations/ingest"
    public static let library = "/api/inspirations"
    public static let recent = "/api/gallery/recent"
    public static let review = "/api/studio/review"
    public static let command = "/api/studio/command"
    public static let commands = "/api/studio/commands"
    public static func edit(_ id: String) -> String { library + "/" + encode(id) }
    public static func thumb(gallery id: String) -> String { "/api/gallery/" + encode(id) + "/thumb" }
    public static func thumb(inspiration id: String) -> String { "/api/inspirations/" + encode(id) + "/thumb" }
    /// 同 JS encodeURIComponent。
    static func encode(_ s: String) -> String {
        var allowed = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        allowed.insert(charactersIn: "-_.!~*'()")
        return s.addingPercentEncoding(withAllowedCharacters: allowed) ?? s
    }
}

/// 上传灵感的请求体（JSON + base64，与 protocol.ts ingestBody 一致）。
public struct IngestBody: Encodable, Sendable {
    public var image: String
    public var filename: String
    public var source_app = "Alba iOS"
    public var note: String
    public var tags: [String]
    public var sentiment: Sentiment
    public var trigger_llm_analysis = true
    public init(meta: Meta, filename: String, image: Data) {
        self.image = image.base64EncodedString()
        self.filename = filename
        note = meta.note
        tags = meta.tags
        sentiment = meta.sentiment
    }
}

/// 审片时电脑上已有更新的改动（409）。latest 是电脑随拒绝一起送回的最新状态，没带就是 nil。
public struct ReviewConflict: Error, LocalizedError, Sendable {
    public let latest: Photo?
    public static let kept = "电脑端已有更新的改动，已为你保留电脑上的最新版本"
    public static let refreshFailed = "电脑端已有更新改动，刷新最新状态失败，请稍后重试"
    public var errorDescription: String? { latest == nil ? Self.refreshFailed : Self.kept }
}

/// 让取消处理能拿到稍后才创建的网络任务。
final class TaskBox: @unchecked Sendable {
    private let lock = NSLock()
    private var task: URLSessionTask?
    private var cancelled = false
    func set(_ t: URLSessionTask) {
        lock.lock()
        task = t
        let stop = cancelled
        lock.unlock()
        if stop { t.cancel() }
    }
    func cancel() {
        lock.lock()
        cancelled = true
        let t = task
        lock.unlock()
        t?.cancel()
    }
}

/// 拒绝一切跳转：电脑地址只认用户照抄的那一个。
final class RedirectRefusal: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

/// 和一台电脑说话的客户端。没有凭证时只能用 health / exchange。
public struct SyncClient: Sendable {
    public let base: String
    public let token: String?

    static let transport: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.urlCache = nil
        config.httpCookieStorage = nil
        config.httpShouldSetCookies = false
        return URLSession(configuration: config, delegate: RedirectRefusal(), delegateQueue: nil)
    }()

    public init(base: String, token: String? = nil) {
        self.base = base
        self.token = token
    }
    public init(_ session: Session) { self.init(base: session.base, token: session.token) }

    // MARK: 配对

    public func probe() async throws -> Health {
        let info: Health = try await get(Paths.health)
        guard info.ok, info.app == "alba", info.protocolVersion == "0.1" else {
            throw AlbaError("这个地址上没有找到 Alba 电脑端，请核对地址和端口")
        }
        return info
    }

    /// 用 6 位配对码换取这台手机专属的连接凭证。
    public static func exchange(base: String, code: String, deviceName: String = "Alba · iPhone",
                                platform: String = "ios") async throws -> Session {
        guard code.count == 6, code.allSatisfy(\.isASCIIDigit) else { throw AlbaError("请输入 6 位数字配对码") }
        let client = SyncClient(base: base)
        _ = try await client.probe()
        struct Body: Encodable { let code, deviceName, platform: String }
        struct Answer: Decodable {
            let ok: Bool?
            let token, deviceId, serverName, protocolVersion: String?
        }
        let g: Answer
        do {
            g = try await client.send(Paths.exchange, body: Body(code: code, deviceName: deviceName, platform: platform))
        } catch let e as AlbaError where e.status == 401 {
            throw AlbaError("配对码不对或已过期，请在电脑上重新生成配对码再试", status: 401)
        } catch let e as AlbaError where e.status == 403 {
            throw AlbaError("电脑端还没有打开“连接手机”，请先在电脑上打开再生成配对码", status: 403)
        } catch let e as AlbaError where e.status == 429 {
            throw AlbaError("试错次数太多了，请稍等一分钟再输入配对码", status: 429)
        }
        guard g.ok == true, let token = g.token, !token.isEmpty, let deviceId = g.deviceId, !deviceId.isEmpty,
            let serverName = g.serverName, !serverName.isEmpty, g.protocolVersion == "0.1"
        else { throw AlbaError("电脑端返回的配对信息不完整，请在电脑上重新生成配对码再试") }
        return Session(grant: Grant(base: base, serverName: serverName, deviceId: deviceId, protocolVersion: "0.1"),
                       token: token)
    }

    /// 确认凭证仍有效、对面仍是同一台电脑。
    public func ping(expecting grant: Grant) async throws {
        struct Answer: Decodable { let ok: Bool?; let deviceId, serverName: String? }
        let r: Answer = try await get(Paths.ping)
        guard r.ok == true, r.deviceId == grant.deviceId, r.serverName == grant.serverName else {
            throw AlbaError("这个地址上的电脑已经换了，请重新配对")
        }
    }

    // MARK: 灵感、成片、任务

    public func library() async throws -> [Inspiration] { try await get(Paths.library) }
    public func photos() async throws -> [Photo] { try await get(Paths.recent) }
    public func commands() async throws -> [Receipt] { try await get(Paths.commands) }
    public func send(_ command: StudioCommand) async throws -> Receipt { try await send(Paths.command, body: command) }
    public func ingest(_ body: IngestBody) async throws -> Inspiration { try await send(Paths.ingest, body: body) }
    public func edit(id: String, meta: Meta) async throws -> Inspiration {
        try await send(Paths.edit(id), body: meta, method: "PATCH")
    }
    /// 提交审片改动：只发用户这次改的字段（只改星级就不带留用/淘汰，反之亦然），
    /// 并带上本机所基于的修订号。电脑上已有更新的改动时电脑会拒绝（409），抛出 ReviewConflict，附电脑上的最新状态。
    public func review(entryId: String, rating: Int? = nil, flag: Int? = nil, expectedRevision: Int?) async throws -> Photo {
        struct Body: Encodable {
            let entryId: String
            let rating: Int?
            let flag: Int?
            let expectedRevision: Int?
        }
        let enc = JSONEncoder()
        enc.outputFormatting = [.withoutEscapingSlashes]
        let payload = try enc.encode(Body(entryId: entryId, rating: rating, flag: flag, expectedRevision: expectedRevision))
        let (data, status) = try await call(Paths.review, body: payload, method: "POST")
        if status == 409 {
            struct Answer: Decodable { let latest: Photo? }
            throw ReviewConflict(latest: (try? JSONDecoder().decode(Answer.self, from: data))?.latest)
        }
        guard (200..<300).contains(status) else {
            throw AlbaError(SyncClient.explain(status, detail: SyncClient.detail(data)), status: status)
        }
        return try decode(data)
    }
    public func thumb(_ path: String) async throws -> Data { try await request(path, binary: true) }

    /// 把离线队列里的一行送到电脑：新图上传，已在电脑上的只改备注。
    public func deliver(_ row: OutboxRow, session: Session, store: OutboxStore) async throws -> Inspiration {
        guard row.server_id == session.serverKey else { throw AlbaError("这张灵感属于另一台电脑") }
        let result: Inspiration
        if let patch = row.patch {
            result = try await edit(id: patch, meta: row.meta)
        } else {
            result = try await ingest(IngestBody(meta: row.meta, filename: row.filename, image: try store.readImage(row.image)))
        }
        guard !result.id.isEmpty, result.sha256 == row.content_sha else {
            throw AlbaError("电脑收到的照片和手机上的不一致，请稍后重试")
        }
        return result
    }

    // MARK: 传输

    func get<T: Decodable>(_ path: String) async throws -> T {
        try decode(try await request(path))
    }
    func send<T: Decodable, B: Encodable>(_ path: String, body: B, method: String = "POST") async throws -> T {
        let enc = JSONEncoder()
        enc.outputFormatting = [.withoutEscapingSlashes]
        return try decode(try await request(path, body: try enc.encode(body), method: method))
    }
    func decode<T: Decodable>(_ data: Data) throws -> T {
        do {
            return try JSONDecoder().decode(T.self, from: data)
        } catch let e as AlbaError {
            throw e
        } catch {
            throw AlbaError("电脑端的回答看不懂，可能电脑和手机上的 Alba 版本不一致，请都更新到最新版")
        }
    }

    public func request(_ path: String, body: Data? = nil, method: String? = nil, binary: Bool = false) async throws -> Data {
        let (data, status) = try await call(path, body: body, method: method, binary: binary)
        guard (200..<300).contains(status) else {
            throw AlbaError(SyncClient.explain(status, detail: SyncClient.detail(data)), status: status)
        }
        return data
    }

    /// 发出一个请求，返回正文和状态码。发之前对最终的请求地址再做一次明文终审。
    func call(_ path: String, body: Data? = nil, method: String? = nil, binary: Bool = false) async throws -> (Data, Int) {
        if HostPolicy.plainHttpBlocked(base) { throw AlbaError(HostPolicy.httpsOnlyMessage) }
        guard let url = URL(string: base + path) else { throw AlbaError(HostPolicy.badAddress) }
        var r = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData,
                           timeoutInterval: path == Paths.ingest ? 45 : 12)
        r.httpMethod = method ?? (body == nil ? "GET" : "POST")
        r.setValue(binary ? "image/*" : "application/json", forHTTPHeaderField: "Accept")
        if let token { r.setValue("Bearer " + token, forHTTPHeaderField: "Authorization") }
        if let body {
            r.httpBody = body
            r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        guard let final = r.url, !HostPolicy.plainHttpBlocked(final) else { throw AlbaError(HostPolicy.httpsOnlyMessage) }
        let (data, response) = try await SyncClient.transfer(r)
        return (data, response.statusCode)
    }

    /// 真正发出请求；所在任务被取消（例如换了电脑、预览图滑出屏幕）时同时取消网络请求。
    static func transfer(_ r: URLRequest) async throws -> (Data, HTTPURLResponse) {
        if let url = r.url, HostPolicy.plainHttpBlocked(url) { throw AlbaError(HostPolicy.httpsOnlyMessage) }
        let box = TaskBox()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (done: CheckedContinuation<(Data, HTTPURLResponse), Error>) in
                let task = transport.dataTask(with: r) { data, response, error in
                    if let error {
                        done.resume(throwing: (error as? URLError)?.code == .cancelled
                            ? CancellationError() : AlbaError(SyncClient.networkMessage(error)))
                    } else if let http = response as? HTTPURLResponse {
                        done.resume(returning: (data ?? Data(), http))
                    } else {
                        done.resume(throwing: AlbaError("电脑没有回应，请稍后再试"))
                    }
                }
                box.set(task)
                task.resume()
            }
        } onCancel: {
            box.cancel()
        }
    }

    /// 电脑端错误正文里的 {"error": "..."} 取出来；不是 JSON 就取正文。
    static func detail(_ data: Data) -> String {
        struct Body: Decodable { let error: String }
        if let b = try? JSONDecoder().decode(Body.self, from: data) { return b.error }
        return String(decoding: data.prefix(480), as: UTF8.self)
    }

    /// 电脑端给的原因只在是简短中文说明时才附上；英文、代码、路径之类的技术细节不放进提示。
    static func friendly(_ detail: String) -> String? {
        let t = detail.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty, t.count <= 60,
            t.unicodeScalars.contains(where: { (0x4e00...0x9fff).contains($0.value) }),
            !t.unicodeScalars.contains(where: { "{}<>\\/_=;`$".unicodeScalars.contains($0) }),
            t.unicodeScalars.filter({ ("a"..."z").contains($0) || ("A"..."Z").contains($0) }).count <= 8
        else { return nil }
        return t
    }

    /// 把电脑端返回的错误换成人话；状态码留在括号里，方便对照电脑端记录。
    public static func explain(_ status: Int, detail: String) -> String {
        switch status {
        case 401: return "连接凭证已失效，请到“设备”页解除配对后重新连接"
        case 403: return forbiddenMessage
        case 409: return ReviewConflict.kept
        case 300..<400: return "电脑地址发生了跳转，为了安全没有跟过去，请照抄电脑上显示的地址"
        default:
            let head = status >= 500 ? "电脑端暂时出了点问题，请稍后再试" : "电脑端没有接受这次操作"
            return head + "（代码 \(status)）" + (friendly(detail).map { " · " + $0 } ?? "")
        }
    }
    public static let forbiddenMessage =
        "当前手机可审片和发送新灵感，修改已有备注或远程修图需在电脑端「连接手机」中开启完整权限"

    static func networkMessage(_ error: Error) -> String {
        switch (error as? URLError)?.code {
        case .timedOut?: return "电脑没有及时回应，请确认电脑上的 Alba 开着、手机和电脑在同一网络"
        case .cancelled?: return "连接已取消"
        case .serverCertificateUntrusted?, .serverCertificateHasBadDate?, .serverCertificateHasUnknownRoot?,
             .serverCertificateNotYetValid?, .secureConnectionFailed?:
            return "电脑的加密证书不受信任，请确认地址是否照抄正确"
        default: return "连不上电脑，请确认电脑上的 Alba 开着、手机和电脑在同一网络"
        }
    }
}

/// SHA-256（纯 Swift，iOS 与 Linux 结果一致，用来给照片去重、核对送达）。
public enum SHA256Digest {
    static let k: [UInt32] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ]

    public static func hex(_ data: Data) -> String {
        var h: [UInt32] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
        var bytes = [UInt8](data)
        let bitLength = UInt64(bytes.count) * 8
        bytes.append(0x80)
        while bytes.count % 64 != 56 { bytes.append(0) }
        for i in (0..<8).reversed() { bytes.append(UInt8(truncatingIfNeeded: bitLength >> (UInt64(i) * 8))) }
        var w = [UInt32](repeating: 0, count: 64)
        @inline(__always) func rotr(_ x: UInt32, _ n: UInt32) -> UInt32 { (x >> n) | (x << (32 - n)) }
        for chunk in stride(from: 0, to: bytes.count, by: 64) {
            for i in 0..<16 {
                let j = chunk + i * 4
                w[i] = UInt32(bytes[j]) << 24 | UInt32(bytes[j + 1]) << 16 | UInt32(bytes[j + 2]) << 8 | UInt32(bytes[j + 3])
            }
            for i in 16..<64 {
                let s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
                let s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
                w[i] = w[i - 16] &+ s0 &+ w[i - 7] &+ s1
            }
            var a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7]
            for i in 0..<64 {
                let s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
                let ch = (e & f) ^ (~e & g)
                let t1 = hh &+ s1 &+ ch &+ k[i] &+ w[i]
                let s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
                let maj = (a & b) ^ (a & c) ^ (b & c)
                let t2 = s0 &+ maj
                hh = g; g = f; f = e; e = d &+ t1; d = c; c = b; b = a; a = t1 &+ t2
            }
            h[0] &+= a; h[1] &+= b; h[2] &+= c; h[3] &+= d; h[4] &+= e; h[5] &+= f; h[6] &+= g; h[7] &+= hh
        }
        return h.map { word in
            let s = String(word, radix: 16)
            return String(repeating: "0", count: 8 - s.count) + s
        }.joined()
    }
}
