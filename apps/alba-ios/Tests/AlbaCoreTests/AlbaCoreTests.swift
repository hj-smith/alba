import Foundation
import XCTest
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
#if canImport(Glibc)
import Glibc
#elseif canImport(Darwin)
import Darwin
#endif
@testable import AlbaCore

/// 24×16 PNG 渐变小图，上传测试用。
let samplePNG = Data(base64Encoded:
    "iVBORw0KGgoAAAANSUhEUgAAABgAAAAQCAIAAACDRijCAAAAJ0lEQVR4nGPUkKvgYGCgHLEwcDFQBbCMGkQQjIYRYTAaRoTB4AsjAHV4AkoiD2uqAAAAAElFTkSuQmCC")!

func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
    try JSONDecoder().decode(T.self, from: Data(json.utf8))
}
func message(_ body: () throws -> Void) -> String? {
    do { try body(); return nil } catch { return (error as? AlbaError)?.message ?? "\(error)" }
}
func message(_ body: () async throws -> Void) async -> String? {
    do { try await body(); return nil } catch { return (error as? AlbaError)?.message ?? "\(error)" }
}

final class HostPolicyTests: XCTestCase {
    func testPrivateAndPublicHosts() {
        let privateHosts = [
            "localhost", "LOCALHOST", "alba.localhost", "127.0.0.1", "10.2.3.4", "172.16.0.1", "172.31.255.255",
            "192.168.1.8", "100.64.0.1", "100.127.255.254", "169.254.10.1", "[::1]", "::1", "fd00::1", "fc12::3",
            "fe80::1", "[feb0::9]", "studio.local", "darkroom", "darkroom.", "nas.lan", "box.home.arpa",
            "studio.local.", "::ffff:192.168.1.1", "[::ffff:10.0.0.1]", "::ffff:c0a8:101", "fc00::1", "febf::1",
            "127.1.2.3", "dark-room", "x1",
        ]
        for h in privateHosts { XCTAssertTrue(HostPolicy.isPrivateHost(h), h) }
        let publicHosts = [
            "", "alba.example.com", "8.8.8.8", "172.15.0.1", "172.32.0.1", "192.169.1.1", "100.63.0.1",
            "100.128.0.1", "169.253.0.1", "11.0.0.1", "2001:db8::1", "[2001:db8::1]", "fec0::1", "::ffff:8.8.8.8",
            "local.example.com", "300.1.1.1",
        ]
        + R17Adversarial.publicHosts
        for h in publicHosts { XCTAssertFalse(HostPolicy.isPrivateHost(h), h) }
    }

    func testNormalizeAddresses() throws {
        let ok: [(String, String)] = [
            ("192.168.1.8:8787", "http://192.168.1.8:8787"),
            ("  192.168.1.8:8787  ", "http://192.168.1.8:8787"),
            ("darkroom:8787", "http://darkroom:8787"),
            ("studio.local:8787", "http://studio.local:8787"),
            ("nas.home.arpa", "http://nas.home.arpa"),
            ("localhost:8787", "http://localhost:8787"),
            ("100.100.1.1:8787", "http://100.100.1.1:8787"),
            ("alba.example.com", "https://alba.example.com"),
            ("alba.example.com:8443/alba/", "https://alba.example.com:8443/alba"),
            ("100.128.0.1:8787", "https://100.128.0.1:8787"),
            ("fd00::1", "http://[fd00::1]"),
            ("[fe80::1]:8787", "http://[fe80::1]:8787"),
            ("2001:db8::1", "https://[2001:db8::1]"),
            ("HTTP://192.168.1.8:80/", "http://192.168.1.8"),
            ("https://Alba.Example.com:443", "https://alba.example.com"),
            ("http://192.168.1.8:08787", "http://192.168.1.8:8787"),
            ("https://8.8.8.8:8787", "https://8.8.8.8:8787"),
        ]
        for (input, expected) in ok { XCTAssertEqual(try HostPolicy.normalize(input), expected, input) }

        let copy = HostPolicy.copyAddress
        let bad = HostPolicy.badAddress
        let refused: [(String, String)] = [
            ("", copy), ("192.168.1.8 :8787", copy), ("host?x", copy), ("host#x", copy), ("u@192.168.1.8", copy),
            ("http://alba.example.com", HostPolicy.httpsOnlyMessage),
            ("http://8.8.8.8:8787", HostPolicy.httpsOnlyMessage),
            ("http://[2001:db8::1]:8787", HostPolicy.httpsOnlyMessage),
            ("ftp://192.168.1.8", "地址只能以 http:// 或 https:// 开头"),
            ("http:///x", "地址只能以 http:// 或 https:// 开头"),
            ("192.168.1.8:0", bad), ("192.168.1.8:99999", bad), ("192.168.1.8:80a", bad), ("[fd00::1", bad),
        ]
        for (input, expected) in refused {
            XCTAssertEqual(message { _ = try HostPolicy.normalize(input) }, expected, input)
        }
    }

    func testPlainHttpBlocked() {
        XCTAssertFalse(HostPolicy.plainHttpBlocked("http://192.168.1.8:8787"))
        XCTAssertFalse(HostPolicy.plainHttpBlocked("https://alba.example.com"))
        XCTAssertFalse(HostPolicy.plainHttpBlocked("http://[fd00::1]:8787"))
        XCTAssertTrue(HostPolicy.plainHttpBlocked("http://alba.example.com"))
        XCTAssertTrue(HostPolicy.plainHttpBlocked("http://[2001:db8::1]"))
        XCTAssertTrue(HostPolicy.plainHttpBlocked("not an address"))
    }

    func testPublicPlainHttpNeverLeavesThePhone() async {
        let client = SyncClient(base: "http://203.0.113.9:8787", token: "secret")
        let m = await message { _ = try await client.library() }
        XCTAssertEqual(m, HostPolicy.httpsOnlyMessage)
    }
}

final class ModelTests: XCTestCase {
    func testRecipeThreeShapesAndPrecedence() throws {
        let extra = try decode(Inspiration.self, #"{"id":"a","sha256":"s","filename":"f.jpg","extra":{"reversed_recipe":{"exposure_ev":0.333,"contrast":12}}}"#)
        XCTAssertEqual(extra.recipe?.exposure_ev, 0.333)
        XCTAssertEqual(extra.recipe?.contrast, 12)
        let snake = try decode(Inspiration.self, #"{"id":"a","reversed_recipe":{"temperature_k":5600,"mood":"暖金"}}"#)
        XCTAssertEqual(snake.recipe?.temperature_k, 5600)
        XCTAssertEqual(snake.recipe?.mood, "暖金")
        let camel = try decode(Inspiration.self, #"{"id":"a","reversedRecipe":{"highlights":-30}}"#)
        XCTAssertEqual(camel.recipe?.highlights, -30)
        // style_card 里的配方优先于灵感本身
        let card = try decode(Inspiration.self, #"""
            {"id":"a","reversed_recipe":{"shadows":1},
             "style_card":{"analyzer":"llm","summary":"低反差胶片","memory_rules":[],"reversed_recipe":{"shadows":25}}}
            """#)
        XCTAssertEqual(card.recipe?.shadows, 25)
        XCTAssertEqual(card.styleSummary, "低反差胶片")
        let camelCard = try decode(Inspiration.self, #"{"id":"a","styleCard":{"extra":{"reversed_recipe":{"vibrance":8}}}}"#)
        XCTAssertEqual(camelCard.recipe?.vibrance, 8)
        // 不是对象的配方当没有
        let broken = try decode(Inspiration.self, #"{"id":"a","reversed_recipe":[1,2],"style_card":{"summary":""}}"#)
        XCTAssertNil(broken.recipe)
        XCTAssertNil(broken.styleSummary)
        // 显示行与格式
        let rows = try XCTUnwrap(extra.recipe).rows
        XCTAssertEqual(rows.map(\.label), ["曝光", "反差"])
        XCTAssertEqual(Recipe.format(0.333), "0.33")
        XCTAssertEqual(Recipe.format(12), "12")
        XCTAssertEqual(Recipe.format(-1.5), "-1.5")
        XCTAssertEqual(Recipe.format(5600), "5600")
    }

    func testAnalysisProgressAndCarry() throws {
        let queued = try decode(Inspiration.self, #"{"id":"a","llm_analysis_queued":true,"llm_analysis_deferred":false}"#)
        XCTAssertEqual(queued.analysis, "已送达电脑，大模型分析排队中")
        let deferred = try decode(Inspiration.self, #"{"id":"b","llm_analysis_queued":false,"llm_analysis_deferred":true}"#)
        XCTAssertEqual(deferred.analysis, "已送达电脑，等待大模型分析")
        let done = try decode(Inspiration.self, #"{"id":"c","llm_analysis_queued":true,"style_card":{"summary":"通透"}}"#)
        XCTAssertEqual(done.analysis, "")

        let listedA = try decode(Inspiration.self, #"{"id":"a"}"#)
        let listedB = try decode(Inspiration.self, #"{"id":"b"}"#)
        let listedC = try decode(Inspiration.self, #"{"id":"c"}"#)
        let carried = Inspiration.carryAnalysis(previous: [queued, deferred], incoming: [listedA, listedB, listedC])
        XCTAssertEqual(carried[0].analysis, "已送达电脑，大模型分析排队中")
        XCTAssertEqual(carried[1].analysis, "已送达电脑，等待大模型分析")
        XCTAssertEqual(carried[2].analysis, "")
        // 新回执自带进度字段时以新的为准
        let fresh = try decode(Inspiration.self, #"{"id":"a","llm_analysis_queued":false}"#)
        XCTAssertEqual(Inspiration.carryAnalysis(previous: [queued], incoming: [fresh])[0].analysis, "")
        // 电脑给出风格卡后不再显示等待
        let analysed = try decode(Inspiration.self, #"{"id":"a","style_card":{"summary":"暖调"}}"#)
        XCTAssertEqual(Inspiration.carryAnalysis(previous: [queued], incoming: [analysed])[0].analysis, "")
    }

    func testKeepNewerReview() {
        let local = [Photo(id: "p1", filename: "a", rating: 5, flag: 1, revision: 4),
                     Photo(id: "p2", filename: "b", rating: 1, flag: 0, revision: 2),
                     Photo(id: "p3", filename: "c", rating: 2, flag: 0)]
        let incoming = [Photo(id: "p1", filename: "a", rating: 3, flag: 0, revision: 3),
                        Photo(id: "p2", filename: "b", rating: 4, flag: -1, revision: 5),
                        Photo(id: "p3", filename: "c", rating: 3, flag: 1, revision: 1),
                        Photo(id: "p4", filename: "d", rating: 0, flag: 0)]
        let merged = Photo.keepNewerReview(local: local, incoming: incoming)
        XCTAssertEqual(merged[0].rating, 5)
        XCTAssertEqual(merged[0].flag, 1)
        XCTAssertEqual(merged[0].revision, 4)
        XCTAssertEqual(merged[1], incoming[1])
        XCTAssertEqual(merged[2], incoming[2])
        XCTAssertEqual(merged.count, 4)
        XCTAssertEqual(merged[0].marks, "★★★★★  留用")
        XCTAssertEqual(merged[1].marks, "★★★★☆  淘汰")
    }

    func testReconcileKeepsFinishedReceipts() throws {
        let done = try decode(Receipt.self, #"{"id":"j1","command":"redevelop","status":"done","updatedAt":"t"}"#)
        let running = try decode(Receipt.self, #"{"id":"j2","command":"redevelop","status":"running","updatedAt":"t"}"#)
        let restartedDone = try decode(Receipt.self, #"{"id":"j1","command":"redevelop","status":"queued","updatedAt":"t2"}"#)
        let restartedRunning = try decode(Receipt.self, #"{"id":"j2","command":"redevelop","status":"queued","updatedAt":"t2"}"#)
        let merged = Receipt.reconcile(previous: [done, running], incoming: [restartedDone, restartedRunning])
        XCTAssertEqual(merged.map(\.status), ["done", "queued"])
    }

    func testCountsAndStatusText() throws {
        let camel = try decode(Receipt.self, #"{"id":"1","command":"hetero_batch","status":"partial_failed","succeededCount":8,"failedCount":"2","totalCount":10,"updatedAt":""}"#)
        XCTAssertEqual(camel.statusText, "部分失败 · 成功 8 / 失败 2 / 共 10")
        let snake = try decode(Receipt.self, #"{"id":"2","command":"hetero_batch","status":"partial_failed","succeeded_count":3,"failed_count":1,"skipped_count":2,"total_count":6,"result_summary":"4 张需要人工","updated_at":""}"#)
        XCTAssertEqual(snake.statusText, "部分失败 · 成功 3 / 失败 1 / 跳过 2 / 共 6 · 4 张需要人工")
        let desktop = try decode(Receipt.self, #"{"id":"3","command":"hetero_batch","status":"partial_failed","extra":{"completedPhotos":5,"failedPhotos":1,"totalPhotos":6}}"#)
        XCTAssertEqual(desktop.counts, Receipt.Counts(ok: 5, failed: 1, skipped: nil, total: 6))
        let empty = try decode(Receipt.self, #"{"id":"4","command":"hetero_batch","status":"partial_failed","succeededCount":""}"#)
        XCTAssertEqual(empty.statusText, "部分失败 · 部分照片未处理，请在电脑查看明细")
        let failed = try decode(Receipt.self, #"{"id":"5","command":"redevelop","status":"failed"}"#)
        XCTAssertEqual(failed.statusText, "失败 · 电脑未返回原因")
        let odd = try decode(Receipt.self, #"{"id":"6","command":"apply_inspiration","status":"warming","resultSummary":"稍等"}"#)
        XCTAssertEqual(odd.statusText, "状态待电脑确认 · 稍等")
        XCTAssertEqual(odd.kindLabel, "套用灵感")
    }

    func testCommandAndReviewBodies() throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        func json(_ c: StudioCommand) throws -> String { String(decoding: try enc.encode(c), as: UTF8.self) }
        XCTAssertEqual(try json(.redevelop(targetId: "p1", prompt: "压高光提暗部")),
                       #"{"command":"redevelop","prompt":"压高光提暗部","targetId":"p1"}"#)
        XCTAssertEqual(try json(.applyInspiration(targetId: "i9", prompt: "")),
                       #"{"command":"apply_inspiration","prompt":"","targetId":"i9"}"#)
        XCTAssertEqual(try json(.heteroBatch(persona: .filmArt, diversity: 0.55)),
                       #"{"command":"hetero_batch","diversity":0.55,"persona":"film-art"}"#)
        XCTAssertEqual(Persona.allCases.map(\.label), ["通透交付", "胶片艺术", "高对比纪实", "大胆尝试"])
        XCTAssertEqual(Paths.thumb(gallery: "a b/c"), "/api/gallery/a%20b%2Fc/thumb")
        XCTAssertEqual(Paths.edit("x:y"), "/api/inspirations/x%3Ay")
    }

    func testRealServerJSONShapes() throws {
        // 与 store.rs 序列化一致：上传回执 = 灵感平铺 + 去重/排队字段，extra 平铺在顶层
        let receipt = try decode(Inspiration.self, #"""
            {"id":"9f","sha256":"abc","asset_id":"x","filename":"IMG_1.jpg","source_app":"Alba iOS","source_url":"",
             "scene_bucket":null,"note":"晨光","tags":["暖"],"sentiment":"love",
             "palette_hex":["#101010","#202020","#303030","#404040","#505050"],
             "oklab_summary":{"shadows":{"count":1}},"style_card":{"analyzer":"","summary":"","memory_rules":[]},
             "created_at":"2026-12-17T00:00:00Z","updated_at":"2026-12-17T00:00:00Z","trashed_at":null,
             "deduplicated":false,"llm_analysis_queued":false,"llm_analysis_deferred":true}
            """#)
        XCTAssertEqual(receipt.sentiment, .love)
        XCTAssertEqual(receipt.sentiment.label, "喜欢")
        XCTAssertEqual(receipt.palette_hex.count, 5)
        XCTAssertEqual(receipt.analysis, "已送达电脑，等待大模型分析")
        let odd = try decode(Inspiration.self, #"{"id":"1","sentiment":"meh"}"#)
        XCTAssertEqual(odd.sentiment, .reference_only)
        let photo = try decode(Photo.self, #"{"id":"g1","filename":"DSC_1.ARW","finished_at":"t","recipe_label":"通透","thumbnail_url":"/api/gallery/g1/thumb","rating":3,"flag":-1,"revision":7,"last_reviewed_at":"t"}"#)
        XCTAssertEqual(photo.revision, 7)
        XCTAssertEqual(photo.flag, -1)
        let command = try decode(Receipt.self, #"{"succeeded_count":0,"failed_count":0,"skipped_count":0,"id":"c1","deviceId":"d","command":"hetero_batch","prompt":"","persona":"commercial","diversity":0.55,"status":"queued","createdAt":"t","updatedAt":"t"}"#)
        XCTAssertEqual(command.statusText, "排队中")
        XCTAssertEqual(Meta.splitTags("暖调，胶片、 银盐 暖调,夜景"), ["暖调", "胶片", "银盐", "夜景"])
    }

    func testSHA256() {
        XCTAssertEqual(SHA256Digest.hex(Data()), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        XCTAssertEqual(SHA256Digest.hex(Data("abc".utf8)), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        XCTAssertEqual(SHA256Digest.hex(Data("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".utf8)),
                       "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
        XCTAssertEqual(SHA256Digest.hex(Data(repeating: 0x61, count: 1000)),
                       "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3")
    }
}

final class OutboxTests: XCTestCase {
    var dir: URL!
    override func setUp() {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("alba-outbox-" + UUID().uuidString)
    }
    override func tearDown() { try? FileManager.default.removeItem(at: dir) }

    let home = Grant(base: "http://192.168.1.8:8787", serverName: "暗房", deviceId: "dev-1", protocolVersion: "0.1")

    func testPersistDedupeAndLatestNote() throws {
        let store = try OutboxStore(directory: dir)
        let a = try store.persistImage(samplePNG, filename: "a.png", mime: "image/png")
        let again = try store.persistImage(samplePNG, filename: "a-copy.png", mime: "image/png")
        XCTAssertEqual(a.content_sha, again.content_sha)
        XCTAssertEqual(a.content_sha, SHA256Digest.hex(samplePNG))
        let files = try FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasSuffix(".bin") }
        XCTAssertEqual(files.count, 1)
        XCTAssertEqual(message { _ = try store.persistImage(Data(), filename: "e", mime: "image/png") }, "照片是空的，或超过 32 MB")

        try store.addDraft(a)
        try store.addDraft(again)
        XCTAssertEqual(store.drafts.count, 1)

        let meta = Meta(note: "逆光", tags: ["暖"], sentiment: .like)
        XCTAssertTrue(try store.enqueue(serverId: home.serverKey, image: a, meta: meta))
        XCTAssertFalse(try store.enqueue(serverId: home.serverKey, image: a, meta: meta))
        let first = try XCTUnwrap(store.rows.first)
        var newer = meta
        newer.note = "逆光，留一点暗部"
        XCTAssertTrue(try store.enqueue(serverId: home.serverKey, image: a, meta: newer))
        XCTAssertEqual(store.rows.count, 1)
        XCTAssertEqual(store.rows[0].meta_version, 2)
        XCTAssertEqual(store.rows[0].note, "逆光，留一点暗部")

        // 旧版本的送达回答不能确认新版本
        try store.settle(first)
        XCTAssertEqual(store.pending(for: home.serverKey).count, 1)
        // 失败记录：错误与尝试次数都留下
        try store.settle(store.rows[0], error: "连不上电脑")
        XCTAssertEqual(store.rows[0].attempts, 1)
        XCTAssertEqual(store.rows[0].error, "连不上电脑")
        XCTAssertNotNil(store.rows[0].last_try)

        // 重开应用：队列与草稿都还在，照片字节完好
        let reopened = try OutboxStore(directory: dir)
        XCTAssertEqual(reopened.rows, store.rows)
        XCTAssertEqual(reopened.drafts, [a])
        XCTAssertEqual(try reopened.readImage(a), samplePNG)

        // 草稿还在用：不删；草稿移走且已送达：删除
        reopened.releaseIfUnused(a)
        XCTAssertTrue(reopened.hasImage(a))
        try reopened.removeDraft(a.content_sha)
        try reopened.settle(reopened.rows[0])
        reopened.releaseIfUnused(a)
        XCTAssertFalse(reopened.hasImage(a))
        XCTAssertEqual(message { _ = try reopened.readImage(a) }, "手机上暂存的照片已损坏，请重新选图")
    }

    func testRecoverAfterRepairingSameComputer() throws {
        let store = try OutboxStore(directory: dir)
        let img = try store.persistImage(samplePNG, filename: "a.png", mime: "image/png")
        let meta = Meta(note: "海边", tags: [], sentiment: .dislike)
        try store.enqueue(serverId: home.serverKey, image: img, meta: meta)
        try store.enqueue(serverId: "", image: img, meta: meta)
        XCTAssertEqual(store.unassigned.count, 1)

        var repaired = home
        repaired.deviceId = "dev-2"
        let stranger = Grant(base: "http://192.168.1.9:8787", serverName: "别的电脑", deviceId: "x", protocolVersion: "0.1")
        XCTAssertEqual(store.recoverable(for: stranger).count, 0)
        let left = store.recoverable(for: repaired)
        XCTAssertEqual(left.count, 1)
        XCTAssertEqual(message { try store.assign(left[0], to: stranger) }, "请先重新配对原电脑")
        try store.assign(left[0], to: repaired)
        XCTAssertEqual(store.pending(for: repaired.serverKey).count, 1)
        XCTAssertEqual(store.recoverable(for: repaired).count, 0)
        // 同一张照片已在同步，配对前那份暂不能再派
        XCTAssertEqual(message { try store.assign(store.unassigned[0], to: repaired) }, "这张照片有修改正在同步，完成后再恢复")
        XCTAssertEqual(Grant.parts(of: repaired.serverKey), ["http://192.168.1.8:8787", "暗房", "dev-2"])
        XCTAssertFalse(repaired.serverKey.contains("\\/"))
    }
}

// MARK: - 本地临时 HTTP 服务：模拟电脑端的各种回答

final class StubServer: @unchecked Sendable {
    struct Request { var method: String; var path: String; var headers: [String: String]; var body: Data }
    typealias Handler = @Sendable (Request) -> (Int, [String: String], Data)
    let fd: Int32
    let port: Int
    private let lock = NSLock()
    private var log: [Request] = []
    var requests: [Request] { lock.lock(); defer { lock.unlock() }; return log }

    init(_ handler: @escaping Handler) throws {
        #if canImport(Glibc)
        fd = socket(AF_INET, Int32(SOCK_STREAM.rawValue), 0)
        #else
        fd = socket(AF_INET, SOCK_STREAM, 0)
        #endif
        var yes: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let fd = fd
        _ = withUnsafePointer(to: &addr) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, len) } }
        listen(fd, 16)
        _ = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &len) }
        }
        port = Int(UInt16(bigEndian: addr.sin_port))
        let thread = Thread { [weak self] in
            while true {
                let client = accept(fd, nil, nil)
                if client < 0 { return }
                self?.serve(client, handler)
            }
        }
        thread.start()
    }
    var base: String { "http://127.0.0.1:\(port)" }
    func stop() {
        shutdown(fd, Int32(SHUT_RDWR))
        close(fd)
    }

    private func serve(_ client: Int32, _ handler: Handler) {
        defer { close(client) }
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 65536)
        func readMore() -> Bool {
            let n = recv(client, &chunk, chunk.count, 0)
            if n <= 0 { return false }
            buffer.append(contentsOf: chunk[0..<n])
            return true
        }
        let marker = Data("\r\n\r\n".utf8)
        while buffer.range(of: marker) == nil { if !readMore() { return } }
        let headEnd = buffer.range(of: marker)!
        let head = String(decoding: buffer[..<headEnd.lowerBound], as: UTF8.self).components(separatedBy: "\r\n")
        let first = head[0].split(separator: " ")
        var headers: [String: String] = [:]
        for line in head.dropFirst() {
            if let i = line.firstIndex(of: ":") {
                headers[line[..<i].lowercased()] = line[line.index(after: i)...].trimmingCharacters(in: .whitespaces)
            }
        }
        let length = Int(headers["content-length"] ?? "0") ?? 0
        while buffer.count - headEnd.upperBound < length { if !readMore() { break } }
        let body = buffer[headEnd.upperBound...].prefix(length)
        let req = Request(method: String(first[0]), path: String(first[1]), headers: headers, body: Data(body))
        lock.lock()
        log.append(req)
        lock.unlock()
        let (status, extra, payload) = handler(req)
        var text = "HTTP/1.1 \(status) X\r\nContent-Length: \(payload.count)\r\nConnection: close\r\n"
        for (k, v) in extra { text += "\(k): \(v)\r\n" }
        text += "\r\n"
        let out = Data(text.utf8) + payload
        out.withUnsafeBytes { p in _ = send(client, p.baseAddress, out.count, 0) }
    }
}

final class StubServerTests: XCTestCase {
    let grant = Grant(base: "", serverName: "暗房", deviceId: "dev-1", protocolVersion: "0.1")

    func testErrorsBecomePlainChineseAndRevisionIsSent() async throws {
        let stub = try StubServer { req in
            let json = ["Content-Type": "application/json"]
            switch req.path {
            case "/api/gallery/recent": return (401, json, Data(#"{"error":"设备未配对或已被吊销"}"#.utf8))
            case "/api/inspirations/x": return (403, json, Data(#"{"error":"此设备没有暗房写入权限"}"#.utf8))
            case "/api/studio/review": return (409, json, Data(#"{"error":"revision"}"#.utf8))
            case "/api/studio/commands": return (500, json, Data(#"{"error":"磁盘满了"}"#.utf8))
            case "/api/inspirations": return (422, [:], Data("坏图".utf8))
            case "/api/studio/command": return (302, ["Location": "http://203.0.113.9/steal"], Data())
            case "/api/health": return (200, json, Data(#"{"ok":true,"app":"alba","serverName":"暗房","protocolVersion":"0.2"}"#.utf8))
            default: return (404, [:], Data())
            }
        }
        defer { stub.stop() }
        let client = SyncClient(base: stub.base, token: "t0ken")
        let unauthorized = await message { _ = try await client.photos() }
        XCTAssertEqual(unauthorized, "连接凭证已失效，请到“设备”页解除配对后重新连接")
        let readOnly = await message { _ = try await client.edit(id: "x", meta: Meta(note: "", tags: [], sentiment: .like)) }
        XCTAssertEqual(readOnly, "当前手机可审片和发送新灵感，修改已有备注或远程修图需在电脑端「连接手机」中开启完整权限")
        do {
            _ = try await client.review(entryId: "p1", rating: 4, expectedRevision: 6)
            XCTFail("应当收到 409")
        } catch let c as ReviewConflict {
            XCTAssertNil(c.latest, "电脑没带最新状态")
        }
        let broken = await message { _ = try await client.commands() }
        XCTAssertEqual(broken, "电脑端暂时出了点问题，请稍后再试（代码 500） · 磁盘满了")
        let rejected = await message { _ = try await client.library() }
        XCTAssertEqual(rejected, "电脑端没有接受这次操作（代码 422） · 坏图")
        let redirect = await message { _ = try await client.send(.heteroBatch(persona: .commercial, diversity: 0.2)) }
        XCTAssertEqual(redirect, "电脑地址发生了跳转，为了安全没有跟过去，请照抄电脑上显示的地址")
        let wrongVersion = await message { _ = try await client.probe() }
        XCTAssertEqual(wrongVersion, "这个地址上没有找到 Alba 电脑端，请核对地址和端口")

        let reqs = stub.requests
        XCTAssertFalse(reqs.contains { $0.path == "/steal" }, "跳转不能被跟随")
        let review = try XCTUnwrap(reqs.first { $0.path == "/api/studio/review" })
        let body = try JSONSerialization.jsonObject(with: review.body) as? [String: Any]
        XCTAssertEqual(body?["entryId"] as? String, "p1")
        XCTAssertEqual(body?["expectedRevision"] as? Int, 6)
        XCTAssertEqual(review.headers["authorization"], "Bearer t0ken")
        let edit = try XCTUnwrap(reqs.first { $0.path == "/api/inspirations/x" })
        XCTAssertEqual(edit.method, "PATCH")

        XCTAssertEqual(body?["rating"] as? Int, 4)
        XCTAssertNil(body?["flag"], "只改星级时不带留用/淘汰")

        // 没有修订号的旧数据不带 expectedRevision；只改标记时不带星级
        _ = await message { _ = try await client.review(entryId: "p1", flag: -1, expectedRevision: nil) }
        let old = try XCTUnwrap(stub.requests.last { $0.path == "/api/studio/review" })
        let oldBody = try JSONSerialization.jsonObject(with: old.body) as? [String: Any]
        XCTAssertNil(oldBody?["expectedRevision"])
        XCTAssertNil(oldBody?["rating"])
        XCTAssertEqual(oldBody?["flag"] as? Int, -1)
    }

    func testUnreachableComputer() async throws {
        let stub = try StubServer { _ in (200, [:], Data()) }
        let base = stub.base
        stub.stop()
        let m = await message { _ = try await SyncClient(base: base).probe() }
        XCTAssertEqual(m, "连不上电脑，请确认电脑上的 Alba 开着、手机和电脑在同一网络")
    }
}

// MARK: - 真 alba.exe sync-server 联调（设置 ALBA_LIVE_BASE / ALBA_LIVE_CODE 时运行）

/// 电脑端管理接口（只在本机回环、不带凭证时放行）：签发指定权限的配对码。
func liveAdminCode(_ base: String, scopes: [String]) async throws -> String {
    var r = URLRequest(url: URL(string: base + "/api/device-pair/code")!)
    r.httpMethod = "POST"
    r.setValue("application/json", forHTTPHeaderField: "Content-Type")
    r.httpBody = try JSONSerialization.data(withJSONObject: ["scopes": scopes])
    let (data, response) = try await SyncClient.transfer(r)
    XCTAssertEqual(response.statusCode, 200, String(decoding: data, as: UTF8.self))
    let json = try JSONSerialization.jsonObject(with: data) as? [String: Any]
    return try XCTUnwrap(json?["code"] as? String)
}

final class LiveSyncServerTests: XCTestCase {
    func adminCode(_ base: String, scopes: [String]) async throws -> String {
        try await liveAdminCode(base, scopes: scopes)
    }

    func testFullRoundTripAgainstRealAlbaSyncServer() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let base = env["ALBA_LIVE_BASE"], let code = env["ALBA_LIVE_CODE"] else {
            throw XCTSkip("未设置 ALBA_LIVE_BASE / ALBA_LIVE_CODE，跳过真电脑端联调")
        }
        let photoId = env["ALBA_LIVE_PHOTO"] ?? "live-photo-1"
        func step(_ s: String) { print("【联调】" + s) }

        // health
        let health = try await SyncClient(base: base).probe()
        step("health：\(health.serverName) 协议 \(health.protocolVersion) 版本 \(health.version ?? "?")")

        // exchange：错码先试一次，再用真配对码
        let wrong = await message { _ = try await SyncClient.exchange(base: base, code: "000000") }
        XCTAssertEqual(wrong, "配对码不对或已过期，请在电脑上重新生成配对码再试")
        let short = await message { _ = try await SyncClient.exchange(base: base, code: "12345") }
        XCTAssertEqual(short, "请输入 6 位数字配对码")
        let session = try await SyncClient.exchange(base: base, code: code)
        XCTAssertEqual(session.serverName, health.serverName)
        step("exchange：设备 \(session.deviceId) 已配对")
        let client = SyncClient(session)

        // ping
        try await client.ping(expecting: session.grant)
        var other = session.grant
        other.deviceId = "someone-else"
        let swapped = await message { try await client.ping(expecting: other) }
        XCTAssertEqual(swapped, "这个地址上的电脑已经换了，请重新配对")
        step("ping：通过；换了电脑能识别")

        // ingest：经离线队列送达，核对 SHA-256，再传一次验证去重
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("alba-live-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try OutboxStore(directory: dir)
        let img = try store.persistImage(samplePNG, filename: "晨光.png", mime: "image/png")
        try store.enqueue(serverId: session.serverKey, image: img, meta: Meta(note: "窗边晨光", tags: ["暖调", "低反差"], sentiment: .like))
        let row = try XCTUnwrap(store.pending(for: session.serverKey).first)
        let first = try await client.deliver(row, session: session, store: store)
        try store.settle(row)
        XCTAssertEqual(first.sha256, SHA256Digest.hex(samplePNG))
        XCTAssertEqual(first.deduplicated, false)
        XCTAssertEqual(first.note, "窗边晨光")
        XCTAssertEqual(first.palette_hex.count, 5)
        XCTAssertEqual(store.pending(for: session.serverKey).count, 0)
        step("ingest：\(first.id) sha256 一致，分析状态「\(first.analysis)」")
        let again = try await client.ingest(IngestBody(meta: Meta(note: "又一次", tags: [], sentiment: .like), filename: "dup.png", image: samplePNG))
        XCTAssertEqual(again.id, first.id)
        XCTAssertEqual(again.deduplicated, true)
        step("ingest 去重：同一张图返回同一条灵感，deduplicated=true")

        // library
        let library = try await client.library()
        let listed = try XCTUnwrap(library.first { $0.id == first.id })
        XCTAssertEqual(listed.sha256, first.sha256)
        let carried = Inspiration.carryAnalysis(previous: [first], incoming: library)
        XCTAssertEqual(carried.first { $0.id == first.id }?.analysis, first.analysis)
        let inspThumb = try await client.thumb(Paths.thumb(inspiration: first.id))
        XCTAssertEqual(String(decoding: inspThumb.prefix(4), as: UTF8.self), "RIFF")
        step("library：\(library.count) 条，缩略图 \(inspThumb.count) 字节 WebP")

        // PATCH edit：走离线队列的“改备注”行
        try store.enqueue(serverId: session.serverKey, image: img,
                          meta: Meta(note: "窗边晨光，暗部留细节", tags: ["暖调"], sentiment: .dislike), patch: first.id)
        let patchRow = try XCTUnwrap(store.pending(for: session.serverKey).first)
        let edited = try await client.deliver(patchRow, session: session, store: store)
        XCTAssertEqual(edited.note, "窗边晨光，暗部留细节")
        XCTAssertEqual(edited.tags, ["暖调"])
        XCTAssertEqual(edited.sentiment, .dislike)
        step("edit：备注、标签、避雷已改")

        // recent + 成片缩略图
        let photos = try await client.photos()
        let photo = try XCTUnwrap(photos.first { $0.id == photoId }, "电脑端没有预置成片 \(photoId)")
        let galleryThumb = try await client.thumb(Paths.thumb(gallery: photo.id))
        XCTAssertEqual(Array(galleryThumb.prefix(3)), [0xFF, 0xD8, 0xFF])
        step("recent：\(photos.count) 张成片，\(photo.filename) 修订号 \(photo.revision.map(String.init) ?? "无")")

        // review：带 expectedRevision 打星、留用
        _ = try await client.review(entryId: photo.id, rating: 4, expectedRevision: photo.revision)
        let ack = try await client.review(entryId: photo.id, flag: 1,
                                          expectedRevision: try await client.photos().first { $0.id == photo.id }?.revision)
        XCTAssertEqual(ack.id, photo.id)
        XCTAssertEqual(ack.rating, 4)
        XCTAssertEqual(ack.flag, 1)
        let afterReview = try await client.photos()
        XCTAssertEqual(afterReview.first { $0.id == photo.id }?.rating, 4)
        let merged = Photo.keepNewerReview(local: [ack], incoming: afterReview)
        XCTAssertEqual(merged.first { $0.id == photo.id }?.flag, 1)
        step("review：4 星 + 留用已保存（expectedRevision=\(photo.revision.map(String.init) ?? "无")）")

        // command：批量精修 + 单张重算
        let batch = try await client.send(.heteroBatch(persona: .filmArt, diversity: 0.55))
        XCTAssertEqual(batch.command, "hetero_batch")
        XCTAssertEqual(batch.status, "queued")
        let redo = try await client.send(.redevelop(targetId: photo.id, prompt: "压高光提暗部"))
        XCTAssertEqual(redo.command, "redevelop")
        XCTAssertEqual(redo.prompt, "压高光提暗部")
        step("command：批量精修 \(batch.id)、单张重算 \(redo.id) 已排队")

        // commands：列表里能看到，并等它们走到结束状态
        var jobs: [Receipt] = []
        for _ in 0..<20 {
            jobs = Receipt.reconcile(previous: jobs, incoming: try await client.commands())
            let mine = jobs.filter { $0.id == batch.id || $0.id == redo.id }
            if mine.count == 2, mine.allSatisfy(\.isTerminal) { break }
            try await Task.sleep(nanoseconds: 300_000_000)
        }
        let mine = jobs.filter { $0.id == batch.id || $0.id == redo.id }
        XCTAssertEqual(mine.count, 2)
        for j in mine { step("commands：\(j.kindLabel) · \(j.statusText)") }

        // 只读权限：能打星，不能改备注、不能发修图指令
        let roCode = try await adminCode(base, scopes: ["review_only"])
        let roSession = try await SyncClient.exchange(base: base, code: roCode, deviceName: "Alba · 只读测试")
        let ro = SyncClient(roSession)
        let roReview = try await ro.review(entryId: photo.id, rating: 5, expectedRevision: ack.revision)
        XCTAssertEqual(roReview.rating, 5)
        let roEdit = await message { _ = try await ro.edit(id: first.id, meta: Meta(note: "x", tags: [], sentiment: .like)) }
        XCTAssertEqual(roEdit, SyncClient.explain(403, detail: ""))
        let roCommand = await message { _ = try await ro.send(.redevelop(targetId: photo.id, prompt: "x")) }
        XCTAssertEqual(roCommand, SyncClient.explain(403, detail: ""))
        step("只读设备：打星可以，改备注/发指令被拒（403，人话提示）")

        // 凭证失效
        let revoked = await message { _ = try await SyncClient(base: base, token: "not-a-real-credential").photos() }
        XCTAssertEqual(revoked, "连接凭证已失效，请到“设备”页解除配对后重新连接")
        step("失效凭证：401，提示重新配对")
    }
}

// MARK: - 第 17 轮终审的对抗回归

/// 另一张 24×16 PNG（与 samplePNG 内容不同），受限设备重复上传测试用。
let secondPNG = Data(base64Encoded:
    "iVBORw0KGgoAAAANSUhEUgAAABgAAAAQCAIAAACDRijCAAADgklEQVR42g3MMQevQAAA8PdJIiIiIiKOSBEl4hKnFO+WOC01NNSSaLkl0lJDQy2JlltaWlrex3r/3wf4/fkHuA/wLxAeIDIg3UA+gXIAdQPaAvQZgBEYFJgDsDvgtMCtgV+CoAAwBxEGKAUJAlkI/v75Z3Gfxb+W8Fgis6Tbkk9LOSx1s7TF0mcLjJZBLXOw7M5yWsutLb+0gsKCuRVhC6VWgqwstH6Rx30e/3rC44nMk25PPj3l8NTN0xZPnz0wegb1zMGzO89pPbf2/NILCg/mXoQ9lHoJ8rLQ+0WQ+yD/QuGBIoPSDeUTKgdUN6gtUJ8hGKFBoTlAu4NOC90a+iUMCghzGGGIUpggmIXwF8XcF/NvLDyxyGLpjuUzVo5Y3WJtifU5BmNs0NgcYruLnTZ269gv46CIYR5HOEZpnKA4C+NfhLkP8y8WHiwyLN1YPrFyYHXD2oL1GYMRGxSbA7Y77LTYrbFf4qDAMMcRxijFCcJZiH8R4T7Cv0R4iMiIdBP5JMpB1I1oC9FnAkZiUGIOxO6I0xK3Jn5JgoLAnESYoJQkiGQh+UUV91X8WwlPJbJKuiv5rJSjUrdKWyp9rsBYGbQyh8ruKqet3LryyyooKphXEa5QWiWoysLqFzXc1/BvIzyNyBrpbuSzUY5G3RptafS5AWNj0MYcGrtrnLZx68Yvm6BoYN5EuEFpk6AmC5tf1HNfz7+98PQi66W7l89eOXp167Wl1+cejL1Be3Po7a532t6te7/sg6KHeR/hHqV9gvos7H8R5T7Kv1R4qMiodFP5pMpB1Y1qC9VnCkZqUGoO1O6o01K3pn5Jg4LCnEaYopQmiGYh/UUT9038OwnPJLJJuif5nJRjUrdJWyZ9nsA4GXQyh8nuJqed3HryyykoJphPEZ5QOiVoysLpF63ct/LvKjyryFbpXuVzVY5V3VZtWfV5BeNq0NUcVrtbnXZ169Uv16BYYb5GeEXpmqA1C9dftHPfzr+78Owi26V7l89dOXZ127Vl1+cdjLtBd3PY7W532t2td7/cg2KH+R7hHaV7gvYs3H/RxX0X/17Cc4nsku5LPi/luNTt0pZLny8wXga9zOGyu8tpL7e+/PIKigvmV4QvlF4JurLw+kWM+xj/MuFhImPSzeSTKQdTN6YtTJ8ZGJlBmTkwu2NOy9ya+SULCgZzFmGGUpYgloXs73+jOOqQuFbPNwAAAABJRU5ErkJggg==")!

enum R17Adversarial {
    /// 这些写法都不能被当成局域网主机。
    static let publicHosts = [
        "8。8。8。8", "example。com", "8．8．8．8", "example｡com", "ｄａｒｋｒｏｏｍ", "134744072", "0x08080808", "0X08080808",
        "010.0.0.1", "10.0.0.999", "10.0.0.1.1", "10.1", "0x7f.1", "0x7f.0.0.1", "127.1", "[fc::1]", "fc::1",
        "::ffff:8.8.8.8", "[::ffff:8.8.8.8]", "::ffff:100.128.0.1", "::", "::192.168.1.1", "fe80::1%en0",
        "dark room", "darkroom\\", "-darkroom", "darkroom-", "dark_room", "12345", "0x", "0xdead", "a..b",
        "127.0.0.1\u{0}", "x.local\u{7f}", "nas.example.lan.com",
    ]
}

final class R17HostPolicyTests: XCTestCase {
    func testAmbiguousAndFullWidthHostsNeverGetPlainHttp() {
        let blocked = [
            "http://8。8。8。8", "http://example。com", "http://8．8．8．8:8787", "http://example｡com",
            "http://134744072", "http://134744072:8787", "http://0x08080808:8787", "http://010.0.0.1",
            "http://10.0.0.999", "http://[fc::1]", "http://[fc::1]:8787", "http://[::ffff:8.8.8.8]",
            "http://user@192.168.1.8", "http://192.168.1.8\\@8.8.8.8", "http://192.168.1.8?@8.8.8.8",
            "http://192.168.1.8#@8.8.8.8", "http://192.168.1.8:0", "http://192.168.1.8:65536", "http://192.168.1.8 ",
            "http://192.168.1.8\t", "http://192.168.1.8\u{3000}", "http://[fe80::1%25en0]",
        ]
        for u in blocked { XCTAssertTrue(HostPolicy.plainHttpBlocked(u), u) }
        for u in ["http://192.168.1.8:8787", "http://[::ffff:192.168.1.8]:8787", "http://[fc00::1]", "http://[fe80::1]",
                  "http://darkroom:8787", "https://8.8.8.8", "https://example.com"] {
            XCTAssertFalse(HostPolicy.plainHttpBlocked(u), u)
        }
        // 最终请求 URL 的终审（Foundation 已解析好的 URL）
        for u in ["http://134744072:8787/api/health", "http://0x08080808/api/health", "http://[fc::1]/api/health",
                  "http://8.8.8.8/api/health", "http://u:p@192.168.1.8/api/health", "ftp://192.168.1.8/x"] {
            XCTAssertTrue(HostPolicy.plainHttpBlocked(URL(string: u)!), u)
        }
        XCTAssertFalse(HostPolicy.plainHttpBlocked(URL(string: "http://192.168.1.8:8787/api/health")!))
        XCTAssertFalse(HostPolicy.plainHttpBlocked(URL(string: "https://8.8.8.8/api/health")!))
        // Foundation 若把全角点号映射成 8.8.8.8，终审照样拦下
        for u in ["http://8。8。8。8/api/health", "http://example。com/api/health"] {
            if let url = URL(string: u) { XCTAssertTrue(HostPolicy.plainHttpBlocked(url), u) }
        }
    }

    func testNormalizeRefusesAmbiguousAddresses() {
        let copy = HostPolicy.copyAddress, bad = HostPolicy.badAddress, https = HostPolicy.httpsOnlyMessage
        let refused: [(String, String)] = [
            ("8。8。8。8", copy), ("http://8。8。8。8", copy), ("http://example。com", copy), ("example｡com:8787", copy),
            ("192.168.1.8\\x", copy), ("134744072", bad), ("http://134744072", bad), ("0x08080808", bad),
            ("http://0x08080808:8787", bad), ("010.0.0.1", bad), ("http://010.0.0.1", bad), ("10.0.0.999", bad),
            ("http://10.0.0.999:8787", bad), ("10.1:8787", bad), ("http://dark_room", bad), ("http://[1:2:3]", bad),
            ("http://[fc::1]", https), ("http://[::ffff:8.8.8.8]:8787", https), ("http://192.168.1.8:00000", bad),
            ("http://192.168.1.8:65536", bad),
        ]
        for (input, expected) in refused {
            XCTAssertEqual(message { _ = try HostPolicy.normalize(input) }, expected, input)
        }
        let ok: [(String, String)] = [
            ("[fc::1]:8787", "https://[fc::1]:8787"),
            ("::ffff:8.8.8.8", "https://[::ffff:8.8.8.8]"),
            ("http://[::ffff:192.168.1.8]:8787", "http://[::ffff:192.168.1.8]:8787"),
            ("fc00::1", "http://[fc00::1]"),
            ("10.0.0.1", "http://10.0.0.1"),
            ("0.0.0.0:8787", "https://0.0.0.0:8787"),
            ("Dark-Room:8787", "http://dark-room:8787"),
        ]
        for (input, expected) in ok { XCTAssertEqual(try HostPolicy.normalize(input), expected, input) }
    }

    func testClientRefusesAmbiguousBaseBeforeSending() async {
        for base in ["http://134744072:8787", "http://0x08080808", "http://8。8。8。8", "http://[fc::1]:8787",
                     "http://010.0.0.1:8787", "http://10.0.0.999:8787"] {
            let m = await message { _ = try await SyncClient(base: base, token: "secret").library() }
            XCTAssertEqual(m, HostPolicy.httpsOnlyMessage, base)
        }
    }
}

final class R17OutboxTests: XCTestCase {
    var dir: URL!
    override func setUp() {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("alba-r17-" + UUID().uuidString)
    }
    override func tearDown() { try? FileManager.default.removeItem(at: dir) }

    /// 报告复现的流程：首次保存写盘失败 → 恢复后原样重试 → 移除草稿 → 重启：恰好一条完整待发记录。
    func testWriteFailureThenIdenticalRetrySurvivesRestart() throws {
        let store = try OutboxStore(directory: dir)
        let img = try store.persistImage(samplePNG, filename: "晨光.png", mime: "image/png")
        try store.addDraft(img)
        let meta = Meta(note: "窗边晨光", tags: ["暖调"], sentiment: .like)

        let queue = dir.appendingPathComponent("outbox.json")
        try FileManager.default.createDirectory(at: queue, withIntermediateDirectories: false)   // 队列文件暂时不可写
        XCTAssertThrowsError(try store.enqueue(serverId: "", image: img, meta: meta))
        XCTAssertEqual(store.rows.count, 0, "写盘失败时内存不能先变")
        XCTAssertEqual(store.drafts.count, 1)

        try FileManager.default.removeItem(at: queue)
        XCTAssertTrue(try store.enqueue(serverId: "", image: img, meta: meta), "原样重试要真正写入")
        try store.removeDraft(img.content_sha)

        let reopened = try OutboxStore(directory: dir)
        XCTAssertEqual(reopened.rows.count, 1)
        XCTAssertEqual(reopened.rows.first?.note, "窗边晨光")
        XCTAssertEqual(reopened.rows.first?.tags, ["暖调"])
        XCTAssertEqual(reopened.drafts.count, 0)
        XCTAssertTrue(reopened.hasImage(img))
        XCTAssertNil(reopened.recoveryNotice)
    }

    /// 草稿文件写不进去：队列已存、草稿还在，重启后两边一致；再点一次保存把草稿移走。
    func testDraftRemovalFailureKeepsBothSidesConsistent() throws {
        let store = try OutboxStore(directory: dir)
        let img = try store.persistImage(samplePNG, filename: "a.png", mime: "image/png")
        try store.addDraft(img)
        let meta = Meta(note: "海边", tags: [], sentiment: .love)
        XCTAssertTrue(try store.enqueue(serverId: "", image: img, meta: meta))
        let drafts = dir.appendingPathComponent("drafts.json")
        try FileManager.default.removeItem(at: drafts)
        try FileManager.default.createDirectory(at: drafts, withIntermediateDirectories: false)
        XCTAssertThrowsError(try store.removeDraft(img.content_sha))
        XCTAssertEqual(store.drafts.count, 1)
        try FileManager.default.removeItem(at: drafts)
        XCTAssertFalse(try store.enqueue(serverId: "", image: img, meta: meta))
        try store.removeDraft(img.content_sha)
        let reopened = try OutboxStore(directory: dir)
        XCTAssertEqual(reopened.rows.count, 1)
        XCTAssertEqual(reopened.drafts.count, 0)
    }

    func testCorruptQueueIsKeptNotWiped() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let broken = Data(#"[{"content_sha":"abc","note":"窗边"#.utf8)
        try broken.write(to: dir.appendingPathComponent("outbox.json"))
        let store = try OutboxStore(directory: dir)
        XCTAssertEqual(store.rows.count, 0)
        let notice = try XCTUnwrap(store.recoveryNotice)
        XCTAssertTrue(notice.contains("已损坏") && notice.contains("没有被覆盖"), notice)
        let backups = try FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasPrefix("outbox.corrupt.") }
        XCTAssertEqual(backups.count, 1)
        let backup = dir.appendingPathComponent(backups[0])
        XCTAssertEqual(try Data(contentsOf: backup), broken)

        // 之后正常保存不碰备份，重开也不再报
        let img = try store.persistImage(samplePNG, filename: "a.png", mime: "image/png")
        XCTAssertTrue(try store.enqueue(serverId: "", image: img, meta: Meta(note: "新", tags: [], sentiment: .like)))
        XCTAssertEqual(try Data(contentsOf: backup), broken)
        let reopened = try OutboxStore(directory: dir)
        XCTAssertEqual(reopened.rows.count, 1)
        XCTAssertNil(reopened.recoveryNotice)
    }

    func testIllegalDigestNeverTouchesFiles() throws {
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("alba-"), withIntermediateDirectories: true)
        let victim = dir.appendingPathComponent("victim.bin")
        try Data("别删我".utf8).write(to: victim)
        let evil = "/../victim"
        let valid = SHA256Digest.hex(samplePNG)
        let rows = #"""
            [{"content_sha":"\#(evil)","filename":"x","size":1,"mime":"image/jpeg","note":"","tags":[],
              "sentiment":"like","server_id":"","meta_version":1},
             {"content_sha":"\#(valid)","filename":"ok.png","size":1,"mime":"image/png","note":"留着","tags":[],
              "sentiment":"like","server_id":"","meta_version":1}]
            """#
        try Data(rows.utf8).write(to: dir.appendingPathComponent("outbox.json"))
        try Data(#"[{"content_sha":"\#(valid.uppercased())","filename":"x","size":1,"mime":"image/png"}]"#.utf8)
            .write(to: dir.appendingPathComponent("drafts.json"))

        let store = try OutboxStore(directory: dir)
        XCTAssertEqual(store.rows.map(\.note), ["留着"], "异常编号的行跳过，合法的保留")
        XCTAssertEqual(store.drafts.count, 0)
        let notice = try XCTUnwrap(store.recoveryNotice)
        XCTAssertTrue(notice.contains("编号异常"), notice)

        let bad = ImageRef(content_sha: evil, filename: "x", size: 1, mime: "image/jpeg")
        store.releaseIfUnused(bad)
        XCTAssertTrue(FileManager.default.fileExists(atPath: victim.path), "非法摘要不能删到队列目录外的文件")
        XCTAssertFalse(store.hasImage(bad))
        XCTAssertEqual(message { _ = try store.readImage(bad) }, "手机上暂存的照片已损坏，请重新选图")
        XCTAssertThrowsError(try store.enqueue(serverId: "", image: bad, meta: Meta(note: "", tags: [], sentiment: .like)))
        XCTAssertThrowsError(try store.addDraft(bad))
        for h in ["", String(repeating: "a", count: 63), String(repeating: "A", count: 64), String(repeating: "g", count: 64),
                  String(repeating: "a", count: 65), "../" + String(repeating: "a", count: 61)] {
            XCTAssertFalse(OutboxStore.validDigest(h), h)
        }
        XCTAssertTrue(OutboxStore.validDigest(valid))
    }
}

final class R17NumberTests: XCTestCase {
    func testHugeAndNonFiniteNumbersNeverCrash() throws {
        for v in [1e20, -1e20, Double.infinity, -Double.infinity, Double.nan, Double.greatestFiniteMagnitude, 1e15 + 2] {
            XCTAssertEqual(Recipe.format(v), "—", "\(v)")
            XCTAssertEqual(Receipt.count(v), "—", "\(v)")
        }
        XCTAssertEqual(Recipe.format(1e15), "1000000000000000")
        XCTAssertEqual(Recipe.format(-0.333), "-0.33")
        XCTAssertEqual(Recipe.format(5600), "5600")

        let insp = try decode(Inspiration.self,
                              #"{"id":"a","reversed_recipe":{"exposure_ev":1e20,"contrast":-1e300,"temperature_k":5600}}"#)
        let rows = try XCTUnwrap(insp.recipe).rows
        XCTAssertEqual(rows.map { Recipe.format($0.value) }, ["—", "—", "5600"])

        let job = try decode(Receipt.self, #"""
            {"id":"c","command":"hetero_batch","status":"partial_failed","succeeded_count":1e20,"failed_count":2,
             "total_count":"1e300"}
            """#)
        XCTAssertEqual(job.statusText, "部分失败 · 成功 — / 失败 2 / 共 —")
        let odd = try decode(Receipt.self, #"{"id":"d","command":"x","status":"exploded_v2"}"#)
        XCTAssertEqual(odd.statusText, "状态待电脑确认")
    }
}

final class R17ReviewStubTests: XCTestCase {
    func testConflictCarriesLatestAndOnlyChangedFieldsAreSent() async throws {
        let stub = try StubServer { req in
            let latest = #"{"id":"p1","filename":"a.jpg","finished_at":"t","rating":2,"flag":1,"revision":2}"#
            return (409, ["Content-Type": "application/json"],
                    Data(#"{"error":"revision mismatch","latest":\#(latest)}"#.utf8))
        }
        defer { stub.stop() }
        let client = SyncClient(base: stub.base, token: "t")
        do {
            _ = try await client.review(entryId: "p1", flag: -1, expectedRevision: 1)
            XCTFail("应当收到 409")
        } catch let c as ReviewConflict {
            let latest = try XCTUnwrap(c.latest)
            XCTAssertEqual([latest.rating, latest.flag, latest.revision], [2, 1, 2])
            XCTAssertEqual(c.localizedDescription, ReviewConflict.kept)
        }
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: try XCTUnwrap(stub.requests.last).body) as? [String: Any])
        XCTAssertEqual(Set(body.keys), ["entryId", "flag", "expectedRevision"])
        XCTAssertEqual(ReviewConflict(latest: nil).localizedDescription, ReviewConflict.refreshFailed)
    }

    func testTechnicalDetailStaysOutOfMessage() {
        XCTAssertEqual(SyncClient.explain(400, detail: #"invalid type: string "x", expected u8 at line 1 column 9"#),
                       "电脑端没有接受这次操作（代码 400）")
        XCTAssertEqual(SyncClient.explain(404, detail: "找不到成片：/Users/x/raw/DSC_1.ARW"), "电脑端没有接受这次操作（代码 404）")
        XCTAssertEqual(SyncClient.explain(500, detail: "thread 'tokio-runtime' panicked at src/store.rs:12"),
                       "电脑端暂时出了点问题，请稍后再试（代码 500）")
        XCTAssertEqual(SyncClient.explain(500, detail: "磁盘满了"), "电脑端暂时出了点问题，请稍后再试（代码 500） · 磁盘满了")
        XCTAssertEqual(SyncClient.explain(403, detail: "whatever"), SyncClient.forbiddenMessage)
    }

    func testMixedValidAndInvalidOutboxAndDraftsSurviveRestartWithoutEditing() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("alba-mixed-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try OutboxStore(directory: dir)
        let img = try store.persistImage(Data("valid-photo-bytes".utf8), filename: "keep.jpg", mime: "image/jpeg")
        try store.addDraft(img)
        _ = try store.enqueue(serverId: "", image: img, meta: Meta(note: "保留这条合法记录", tags: ["日落"], sentiment: .like))

        // 在 outbox.json 与 drafts.json 里各自混入一条异常编号记录
        let validRow = store.rows[0]
        let badRow = OutboxRow(content_sha: "not-a-valid-64-hex-digest", filename: "bad.jpg", size: 10, mime: "image/jpeg",
                               note: "bad", tags: [], sentiment: .like, server_id: "", meta_version: 1,
                               error: nil, sent: nil, patch: nil, attempts: nil, last_try: nil)
        let enc = JSONEncoder()
        try enc.encode([validRow, badRow]).write(to: dir.appendingPathComponent("outbox.json"), options: .atomic)
        let badDraft = ImageRef(content_sha: "INVALID_DIGEST_SHORT", filename: "bad2.jpg", size: 10, mime: "image/jpeg")
        try enc.encode([img, badDraft]).write(to: dir.appendingPathComponent("drafts.json"), options: .atomic)

        // 首次打开：跳过异常条目，留存备份，内存中看到合法记录与草稿
        let firstOpen = try OutboxStore(directory: dir)
        XCTAssertEqual(firstOpen.rows.count, 1)
        XCTAssertEqual(firstOpen.rows[0].note, "保留这条合法记录")
        XCTAssertEqual(firstOpen.drafts.count, 1)
        XCTAssertEqual(firstOpen.drafts[0].content_sha, img.content_sha)
        XCTAssertNotNil(firstOpen.recoveryNotice)

        // 不做任何操作直接重启：合法记录、草稿与原始备份必须全部仍在
        let secondOpen = try OutboxStore(directory: dir)
        XCTAssertEqual(secondOpen.rows.count, 1)
        XCTAssertEqual(secondOpen.rows[0].note, "保留这条合法记录")
        XCTAssertEqual(secondOpen.drafts.count, 1)
        XCTAssertEqual(secondOpen.drafts[0].content_sha, img.content_sha)
        XCTAssertNil(secondOpen.recoveryNotice)
        let files = try FileManager.default.contentsOfDirectory(atPath: dir.path)
        XCTAssertTrue(files.contains { $0.hasPrefix("outbox.corrupt.") && $0.hasSuffix(".json") })
        XCTAssertTrue(files.contains { $0.hasPrefix("drafts.corrupt.") && $0.hasSuffix(".json") })
    }

    func testMixedValidAndTypeCorruptElementsSurviveRestartWithoutEditing() throws {
        // 覆盖五种异常元素：非法字符串、数字字段、null 字段、顶层 null 元素、顶层数字元素（每个文件 2 条合法 + 1 条异常）
        let cases: [(String, String, String)] = [
            ("string",
             #"{"content_sha":"INVALID","filename":"bad.jpg","size":1,"mime":"image/jpeg","note":"x","tags":[],"sentiment":"like","server_id":"","meta_version":1}"#,
             #"{"content_sha":"INVALID","filename":"bad.jpg","size":1,"mime":"image/jpeg"}"#),
            ("number-field",
             #"{"content_sha":123,"filename":"bad.jpg","size":1,"mime":"image/jpeg","note":"x","tags":[],"sentiment":"like","server_id":"","meta_version":1}"#,
             #"{"content_sha":123,"filename":"bad.jpg","size":1,"mime":"image/jpeg"}"#),
            ("null-field",
             #"{"content_sha":null,"filename":"bad.jpg","size":1,"mime":"image/jpeg","note":"x","tags":[],"sentiment":"like","server_id":"","meta_version":1}"#,
             #"{"content_sha":null,"filename":"bad.jpg","size":1,"mime":"image/jpeg"}"#),
            ("top-null", "null", "null"),
            ("top-number", "123", "123")
        ]
        for (label, badRow, badDraft) in cases {
            let dir = FileManager.default.temporaryDirectory.appendingPathComponent("alba-lossy-\(label)-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: dir) }
            let store = try OutboxStore(directory: dir)
            let img1 = try store.persistImage(Data("photo-one-\(label)".utf8), filename: "a.jpg", mime: "image/jpeg")
            let img2 = try store.persistImage(Data("photo-two-\(label)".utf8), filename: "b.jpg", mime: "image/jpeg")
            try store.addDraft(img1)
            try store.addDraft(img2)
            _ = try store.enqueue(serverId: "", image: img1, meta: Meta(note: "合法一", tags: [], sentiment: .like))
            _ = try store.enqueue(serverId: "", image: img2, meta: Meta(note: "合法二", tags: [], sentiment: .like))

            let enc = JSONEncoder()
            let r1 = String(decoding: try enc.encode(store.rows[0]), as: UTF8.self)
            let r2 = String(decoding: try enc.encode(store.rows[1]), as: UTF8.self)
            let rawOutbox = Data("[\(r1),\(badRow),\(r2)]".utf8)
            try rawOutbox.write(to: dir.appendingPathComponent("outbox.json"), options: .atomic)

            let d1 = String(decoding: try enc.encode(img1), as: UTF8.self)
            let d2 = String(decoding: try enc.encode(img2), as: UTF8.self)
            let rawDrafts = Data("[\(d1),\(badDraft),\(d2)]".utf8)
            try rawDrafts.write(to: dir.appendingPathComponent("drafts.json"), options: .atomic)

            let firstOpen = try OutboxStore(directory: dir)
            XCTAssertEqual(firstOpen.rows.map(\.note), ["合法一", "合法二"], "[\(label)] first open rows")
            XCTAssertEqual(firstOpen.drafts.map(\.content_sha), [img1.content_sha, img2.content_sha], "[\(label)] first open drafts")
            XCTAssertNotNil(firstOpen.recoveryNotice, "[\(label)] recovery notice")

            let secondOpen = try OutboxStore(directory: dir)
            XCTAssertEqual(secondOpen.rows.map(\.note), ["合法一", "合法二"], "[\(label)] restart rows")
            XCTAssertEqual(secondOpen.drafts.map(\.content_sha), [img1.content_sha, img2.content_sha], "[\(label)] restart drafts")
            XCTAssertNil(secondOpen.recoveryNotice, "[\(label)] restart notice")
            let files = try FileManager.default.contentsOfDirectory(atPath: dir.path)
            let outboxBackup = try XCTUnwrap(files.first { $0.hasPrefix("outbox.corrupt.") && $0.hasSuffix(".json") })
            let draftsBackup = try XCTUnwrap(files.first { $0.hasPrefix("drafts.corrupt.") && $0.hasSuffix(".json") })
            XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent(outboxBackup)), rawOutbox, "[\(label)] outbox backup exact")
            XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent(draftsBackup)), rawDrafts, "[\(label)] drafts backup exact")
        }
    }
}

// MARK: - 真 alba.exe：双设备并发审片 409 + 增量合并；受限设备重复上传不覆盖备注

final class R17LiveTests: XCTestCase {
    func testConcurrentReviewAndRestrictedDuplicateAgainstRealServer() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let base = env["ALBA_LIVE_BASE"] else { throw XCTSkip("未设置 ALBA_LIVE_BASE，跳过真电脑端联调") }
        let photoId = env["ALBA_LIVE_PHOTO2"] ?? "live-photo-2"
        func step(_ s: String) { print("【R17 联调】" + s) }

        let a = try await SyncClient.exchange(base: base, code: try await liveAdminCode(base, scopes: []),
                                              deviceName: "Alba · 甲")
        let b = try await SyncClient.exchange(base: base, code: try await liveAdminCode(base, scopes: []),
                                              deviceName: "Alba · 乙")
        let ca = SyncClient(a), cb = SyncClient(b)
        let listA = try await ca.photos(), listB = try await cb.photos()
        let start = try XCTUnwrap(listA.first { $0.id == photoId }, "电脑端没有预置成片 \(photoId)")
        XCTAssertEqual([start.rating, start.flag, start.revision], [5, 1, 1])
        let stale = try XCTUnwrap(listB.first { $0.id == photoId })   // 乙停在旧页面
        step("起点：5★ 留用 rev \(start.revision ?? 0)，甲乙两台设备各自配对")

        let afterA = try await ca.review(entryId: photoId, rating: 2, expectedRevision: start.revision)
        XCTAssertEqual([afterA.rating, afterA.flag, afterA.revision], [2, 1, 2])
        step("甲只改星级 → 2★ 留用 rev 2")

        do {
            _ = try await cb.review(entryId: photoId, flag: -1, expectedRevision: stale.revision)
            XCTFail("乙基于旧修订号的提交应得到 409")
        } catch let c as ReviewConflict {
            let latest = try XCTUnwrap(c.latest, "409 要带回电脑上的最新状态")
            XCTAssertEqual([latest.rating, latest.flag, latest.revision], [2, 1, 2])
            step("乙用旧 rev 1 只点淘汰 → 409，带回最新 2★ 留用 rev 2")
            let merged = try await cb.review(entryId: photoId, flag: -1, expectedRevision: latest.revision)
            XCTAssertEqual([merged.rating, merged.flag, merged.revision], [2, -1, 3])
        }
        let after = try await ca.photos()
        let readBack = try XCTUnwrap(after.first { $0.id == photoId })
        XCTAssertEqual([readBack.rating, readBack.flag, readBack.revision], [2, -1, 3])
        step("乙按最新状态只提交淘汰 → 回读 2★ 淘汰 rev 3（甲的评分没被覆盖）")

        let ro = SyncClient(try await SyncClient.exchange(base: base,
                                                          code: try await liveAdminCode(base, scopes: ["review_only"]),
                                                          deviceName: "Alba · 受限"))
        let first = try await ca.ingest(IngestBody(meta: Meta(note: "雪地逆光", tags: ["冷调"], sentiment: .love),
                                                   filename: "雪地.png", image: secondPNG))
        let kept = Meta(note: "雪地逆光，保留高光层次", tags: ["冷调", "高调"], sentiment: .love)
        let edited = try await ca.edit(id: first.id, meta: kept)
        XCTAssertEqual(edited.meta, kept)
        let dup = try await ro.ingest(IngestBody(meta: Meta(note: "R17 duplicate", tags: ["覆盖"], sentiment: .dislike),
                                                 filename: "dup.png", image: secondPNG))
        XCTAssertEqual(dup.id, first.id)
        XCTAssertEqual(dup.deduplicated, true)
        let library = try await ca.library()
        let listed = try XCTUnwrap(library.first { $0.id == first.id })
        XCTAssertEqual(listed.meta, kept, "受限设备重复上传不能覆盖已有备注、标签、偏好")
        XCTAssertEqual(listed.filename, first.filename)
        let roEdit = await message { _ = try await ro.edit(id: first.id, meta: Meta(note: "x", tags: [], sentiment: .like)) }
        XCTAssertEqual(roEdit, SyncClient.forbiddenMessage)
        step("受限设备重复上传同图 → deduplicated=true，备注仍是「\(listed.note)」；直接改备注 403 人话提示")
    }
}
