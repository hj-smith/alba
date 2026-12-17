import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

/// 面向用户的错误：message 就是要显示的中文。
public struct AlbaError: Error, LocalizedError, Equatable, Sendable {
    public let message: String
    /// 电脑端返回的 HTTP 状态码（网络层错误时为空）。
    public let status: Int?
    public init(_ message: String, status: Int? = nil) {
        self.message = message
        self.status = status
    }
    public var errorDescription: String? { message }
}

/// 电脑地址规则，逐条对齐 alba-mobile-nsh/src/protocol.ts。
///
/// 明文 HTTP 只用于这些局域网地址：本机回环、RFC 1918 私网、Tailscale CGNAT、IPv4/IPv6 链路本地、IPv6 ULA、
/// 映射到上述私网的 ::ffff:a.b.c.d、mDNS（.local）与只在局域网 DNS 里解析的名字（单段主机名如 darkroom、.lan、.home.arpa）。
/// 公网域名、公网 IPv4 与公网 IPv6 一律只走 HTTPS，没有开关能放宽。
///
/// 判断只看最终请求 URL 里 Foundation 解析出的规范主机：IPv4/IPv6 先换成地址字节再按网段比，
/// 整数、十六进制、八进制、超范围这类含糊的数字地址一律不算局域网。
public enum HostPolicy {
    public static let httpsOnlyMessage =
        "为了保护隐私，通过公网连接电脑时仅支持加密连接（HTTPS）；同一局域网内可直接连接"
    static let badAddress = "电脑地址或端口号不对，请核对后再试"
    static let copyAddress = "请照抄电脑上显示的地址（只用英文字母、数字和半角符号，不要带空格、?、# 或 @）"

    /// 地址里只允许可见的 ASCII 字符；全角点号（。．｡）、空白、控制字符、\ ? # @ 一律不收。
    static func plainText(_ s: String) -> Bool {
        !s.isEmpty && s.unicodeScalars.allSatisfy { u in
            u.value > 0x20 && u.value < 0x7f && !"\\?#@".unicodeScalars.contains(u)
        }
    }

    /// 合法的纯 ASCII DNS 标签：字母数字开头结尾，中间可有连字符，最长 63。
    static func dnsLabel(_ s: Substring) -> Bool {
        let b = Array(s.utf8)
        guard (1...63).contains(b.count) else { return false }
        func alnum(_ c: UInt8) -> Bool { (0x30...0x39).contains(c) || (0x61...0x7a).contains(c) }
        return alnum(b[0]) && alnum(b[b.count - 1]) && b.allSatisfy { alnum($0) || $0 == 0x2d }
    }

    /// 像数字地址的写法（最后一段全是数字，或 0x 开头的十六进制）：系统解析器会把它当成 IPv4。
    static func numericLooking(_ label: Substring) -> Bool {
        if !label.isEmpty, label.allSatisfy(\.isASCIIDigit) { return true }
        let l = label.lowercased()
        return l.hasPrefix("0x") && l.dropFirst(2).allSatisfy(\.isHexDigit)
    }

    /// 标准十进制点分四段（每段 0–255、不带前导零）→ 4 个地址字节；其余写法都返回 nil。
    static func strictIPv4(_ host: String) -> [UInt8]? {
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return nil }
        for p in parts {
            guard (1...3).contains(p.count), p.allSatisfy(\.isASCIIDigit), p == "0" || !p.hasPrefix("0"),
                let n = Int(p), n <= 255
            else { return nil }
        }
        var bytes = [UInt8](repeating: 0, count: 4)
        guard inet_pton(AF_INET, host, &bytes) == 1 else { return nil }
        return bytes
    }

    static func ipv6(_ host: String) -> [UInt8]? {
        guard host.contains(":"), host.utf8.allSatisfy({ $0 < 0x80 }) else { return nil }
        var bytes = [UInt8](repeating: 0, count: 16)
        guard inet_pton(AF_INET6, host, &bytes) == 1 else { return nil }
        return bytes
    }

    static func privateIPv4(_ b: [UInt8]) -> Bool {
        b[0] == 127 || b[0] == 10 || (b[0] == 172 && (b[1] & 0xf0) == 16) || (b[0] == 192 && b[1] == 168)
            || (b[0] == 100 && (b[1] & 0xc0) == 64) || (b[0] == 169 && b[1] == 254)
    }

    static func privateIPv6(_ b: [UInt8]) -> Bool {
        if b == [UInt8](repeating: 0, count: 15) + [1] { return true }               // ::1
        if (b[0] & 0xfe) == 0xfc { return true }                                      // fc00::/7
        if b[0] == 0xfe && (b[1] & 0xc0) == 0x80 { return true }                      // fe80::/10
        if b[0..<10].allSatisfy({ $0 == 0 }) && b[10] == 0xff && b[11] == 0xff {      // ::ffff:a.b.c.d
            return privateIPv4(Array(b[12..<16]))
        }
        return false
    }

    /// 主机是否属于局域网（可用明文 HTTP）。传入 Foundation 解析出的主机名，IPv6 带不带方括号都行。
    public static func isPrivateHost(_ hostname: String) -> Bool {
        let host = canonical(hostname)
        guard plainText(host) else { return false }
        if host.contains(":") { return ipv6(host).map(privateIPv6) ?? false }
        let labels = host.split(separator: ".", omittingEmptySubsequences: false)
        if let last = labels.last, numericLooking(last) {
            return strictIPv4(host).map(privateIPv4) ?? false
        }
        guard labels.allSatisfy(dnsLabel) else { return false }
        if labels.count == 1 { return !numericLooking(labels[0]) }
        return host == "localhost" || host.hasSuffix(".localhost") || host.hasSuffix(".local")
            || host.hasSuffix(".lan") || host.hasSuffix(".home.arpa")
    }

    /// 主机名比较用：去方括号、去结尾点号、小写。
    static func canonical(_ host: String) -> String {
        var h = Substring(host.lowercased())
        if h.hasPrefix("[") && h.hasSuffix("]") { h = h.dropFirst().dropLast() }
        if h.hasSuffix(".") { h = h.dropLast() }
        return String(h)
    }

    /// 两种取法得到的是不是同一台主机：IPv6 按地址字节比，其余按规范写法比。
    static func sameHost(_ a: String, _ b: String) -> Bool {
        let x = canonical(a), y = canonical(b)
        if let p = ipv6(x), let q = ipv6(y) { return p == q }
        return x == y
    }

    /// 最终请求地址的终审：只放行 https，以及发往局域网主机的 http。
    /// 主机取 Foundation 解析出的 URL.host（与 URLComponents 两种取法必须一致）；
    /// 带用户名密码、端口不在 1–65535、主机含非 ASCII 的一律拦下。
    public static func plainHttpBlocked(_ url: URL) -> Bool {
        guard let c = URLComponents(url: url, resolvingAgainstBaseURL: false),
            let scheme = c.scheme?.lowercased(), scheme == "http" || scheme == "https",
            c.user == nil, c.password == nil, let host = url.host, !host.isEmpty,
            sameHost(c.host ?? "", host)
        else { return true }
        if let port = c.port, !(1...65535).contains(port) { return true }
        if scheme == "https" { return false }
        return !isPrivateHost(host)
    }

    /// 公网地址上的明文 HTTP 一律拦下；地址本身解析不了、含全角或特殊字符也不发请求。
    public static func plainHttpBlocked(_ base: String) -> Bool {
        guard plainText(base), let url = try? WebAddress(base), let parsed = URL(string: url.href) else { return true }
        return plainHttpBlocked(parsed)
    }

    /// 把用户照抄的电脑地址变成规范地址。未写协议时：本机与局域网补 http://，其余一律补 https://。
    public static func normalize(_ input: String) throws -> String {
        var value = input.trimmingCharacters(in: .whitespacesAndNewlines)
        if !plainText(value) { throw AlbaError(copyAddress) }
        if !value.contains("://") {
            let host = String(value.split(separator: "/", omittingEmptySubsequences: false)[0])
            if !host.hasPrefix("["), host.split(separator: ":", omittingEmptySubsequences: false).count > 2 {
                value = "[" + host + "]" + value.dropFirst(host.count)
            }
            guard let probe = try? WebAddress("http://" + value) else { throw AlbaError(badAddress) }
            value = (isPrivateHost(probe.hostname) ? "http://" : "https://") + value
        }
        let lower = value.lowercased()
        let rest: Substring? =
            lower.hasPrefix("http://") ? lower.dropFirst(7) : lower.hasPrefix("https://") ? lower.dropFirst(8) : nil
        guard let rest, let first = rest.first, first != "/" else {
            throw AlbaError("地址只能以 http:// 或 https:// 开头")
        }
        guard let url = try? WebAddress(value), !url.hostname.isEmpty, url.port != "0" else {
            throw AlbaError(badAddress)
        }
        // 含糊的数字地址（134744072、0x08080808、010.0.0.1、10.0.0.999……）不收，免得被系统解析成别的地址
        let name = canonical(url.hostname)
        if url.hostname.hasPrefix("[") {
            if ipv6(name) == nil { throw AlbaError(badAddress) }
        } else if strictIPv4(name) == nil {
            let labels = name.split(separator: ".", omittingEmptySubsequences: false)
            if let last = labels.last, numericLooking(last) { throw AlbaError(badAddress) }
            if !labels.allSatisfy(dnsLabel) { throw AlbaError(badAddress) }
        }
        var href = url.href
        while href.hasSuffix("/") { href.removeLast() }
        // 与系统最终发请求时解析出的主机核对一致，再按它判断能否走明文
        guard let parsed = URL(string: href), let host = parsed.host, sameHost(host, name) else {
            throw AlbaError(badAddress)
        }
        if plainHttpBlocked(parsed) { throw AlbaError(httpsOnlyMessage) }
        return href
    }
}

/// 按 WHATWG URL 规则解析 http(s) 地址里用得到的部分：协议小写、主机小写、默认端口去掉、端口前导零去掉。
struct WebAddress: Equatable {
    let scheme: String
    /// 与浏览器 URL.hostname 一致：IPv6 带方括号。
    let hostname: String
    let port: String?
    let path: String
    var href: String { scheme + "://" + hostname + (port.map { ":" + $0 } ?? "") + path }

    init(_ text: String) throws {
        guard let sep = text.range(of: "://") else { throw AlbaError(HostPolicy.badAddress) }
        let scheme = text[..<sep.lowerBound].lowercased()
        guard scheme == "http" || scheme == "https" else { throw AlbaError(HostPolicy.badAddress) }
        let rest = text[sep.upperBound...]
        let slash = rest.firstIndex(of: "/") ?? rest.endIndex
        let authority = rest[..<slash]
        let path = rest[slash...]
        if authority.contains("@") { throw AlbaError(HostPolicy.badAddress) }
        var host: Substring
        var portText: Substring?
        if authority.hasPrefix("[") {
            guard let close = authority.firstIndex(of: "]") else { throw AlbaError(HostPolicy.badAddress) }
            host = authority[...close]
            let inner = authority[authority.index(after: authority.startIndex)..<close]
            guard inner.contains(":"), inner.allSatisfy({ $0.isHexDigit || $0 == ":" || $0 == "." }) else {
                throw AlbaError(HostPolicy.badAddress)
            }
            let after = authority[authority.index(after: close)...]
            if !after.isEmpty {
                guard after.hasPrefix(":") else { throw AlbaError(HostPolicy.badAddress) }
                portText = after.dropFirst()
            }
        } else {
            if let colon = authority.lastIndex(of: ":") {
                host = authority[..<colon]
                portText = authority[authority.index(after: colon)...]
            } else {
                host = authority
            }
            let forbidden: Set<Character> = [" ", "#", "%", "/", ":", "<", ">", "?", "@", "[", "\\", "]", "^", "|"]
            if host.isEmpty || host.contains(where: { forbidden.contains($0) }) {
                throw AlbaError(HostPolicy.badAddress)
            }
        }
        var port: String?
        if let portText, !portText.isEmpty {
            guard portText.allSatisfy(\.isASCIIDigit), portText.count <= 5, let n = Int(portText), n <= 65535 else {
                throw AlbaError(HostPolicy.badAddress)
            }
            let isDefault = (scheme == "http" && n == 80) || (scheme == "https" && n == 443)
            port = isDefault ? nil : String(n)
        }
        self.scheme = scheme
        self.hostname = host.lowercased()
        self.port = port
        self.path = path.isEmpty ? "/" : String(path)
    }
}

extension Character {
    var isASCIIDigit: Bool { ("0"..."9").contains(self) }
}
