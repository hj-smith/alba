#if canImport(UIKit)
import AlbaCore
import Foundation
import Security

/// 电脑配对信息与连接凭证放进 iOS 钥匙串：只在这台手机首次解锁后可读，不随 iCloud / 备份迁到别的设备，
/// 不在任何文件里落明文。
enum KeychainVault {
    static let service = "com.hjsmith.alba.ios.computer"
    static let account = "paired-computer"

    static var query: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: service,
         kSecAttrAccount as String: account]
    }

    /// 先就地更新，没有旧记录才新增：写失败时原来的配对信息还在。
    static func save(_ session: Session) throws {
        let data = try JSONEncoder().encode(session)
        let attrs: [String: Any] = [kSecValueData as String: data,
                                    kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly]
        var status = SecItemUpdate(query as CFDictionary, attrs as CFDictionary)
        if status == errSecItemNotFound {
            var item = query
            item.merge(attrs) { $1 }
            status = SecItemAdd(item as CFDictionary, nil)
        }
        guard status == errSecSuccess else {
            throw AlbaError("没能把配对信息存进手机钥匙串（代码 \(status)），请重启手机后再试")
        }
    }

    static func load() -> Session? {
        var q = query
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let data = out as? Data else { return nil }
        return try? JSONDecoder().decode(Session.self, from: data)
    }

    /// 删掉配对信息；钥匙串没删成就报错，免得界面显示已解绑、重启后凭证还在。
    static func delete() throws {
        let status = SecItemDelete(query as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else {
            throw AlbaError("没能从手机钥匙串里删掉配对信息（代码 \(status)），请稍后再试一次解除配对")
        }
    }
}
#endif
