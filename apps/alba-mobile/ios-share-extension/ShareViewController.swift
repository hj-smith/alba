import CryptoKit
import Foundation
import UIKit
import UniformTypeIdentifiers

/// Native iOS Share Extension for Alba Mobile (`com.hjsmith.alba.ShareExtension`).
///
/// Accepts up to 20 images (`UTType.image` / `public.image`) from any iOS app's system Share Sheet,
/// stages them durably into the shared App Group container (`group.com.hjsmith.alba`), and either:
/// 1) Launches the main Alba app via `alba://share?batch=<batchId>` for tagging/notes, or
/// 2) Directly pushes to the paired desktop Alba server when quick background delivery is configured.
final class ShareViewController: UIViewController {
    private let appGroupIdentifier = "group.com.hjsmith.alba"
    private let shareScheme = "alba"
    private let maxImages = 20

    private var stagedImages: [[String: Any]] = []
    private var batchId: String = ""

    private let statusLabel = UILabel()
    private let openAppButton = UIButton(type: .system)
    private let quickSendButton = UIButton(type: .system)
    private let cancelButton = UIButton(type: .system)

    override func viewDidLoad() {
        super.viewDidLoad()
        setupDarkroomSheetUI()
        stageIncomingImages()
    }

    private func setupDarkroomSheetUI() {
        // ISO 3664 Darkroom neutral gray (#18181A / #222225) + Dawn Gold (#E2B478)
        view.backgroundColor = UIColor(red: 24/255, green: 24/255, blue: 26/255, alpha: 0.96)

        let card = UIView()
        card.backgroundColor = UIColor(red: 34/255, green: 34/255, blue: 37/255, alpha: 1.0)
        card.layer.cornerRadius = 18
        card.layer.borderWidth = 1
        card.layer.borderColor = UIColor(white: 1.0, alpha: 0.1).cgColor
        card.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(card)

        let titleLabel = UILabel()
        titleLabel.text = "Alba 晨曦 · 随手收图"
        titleLabel.font = .systemFont(ofSize: 17, weight: .semibold)
        titleLabel.textColor = UIColor(red: 236/255, green: 236/255, blue: 239/255, alpha: 1.0)
        titleLabel.translatesAutoresizingMaskIntoConstraints = false

        statusLabel.text = "正在读取分享的图片…"
        statusLabel.font = .systemFont(ofSize: 13, weight: .regular)
        statusLabel.textColor = UIColor(red: 152/255, green: 152/255, blue: 160/255, alpha: 1.0)
        statusLabel.numberOfLines = 0
        statusLabel.translatesAutoresizingMaskIntoConstraints = false

        let accent = UIColor(red: 226/255, green: 180/255, blue: 120/255, alpha: 1.0)
        let darkFg = UIColor(red: 24/255, green: 24/255, blue: 26/255, alpha: 1.0)

        openAppButton.setTitle("在 Alba 里写备注再发送", for: .normal)
        openAppButton.backgroundColor = accent
        openAppButton.setTitleColor(darkFg, for: .normal)
        openAppButton.titleLabel?.font = .systemFont(ofSize: 15, weight: .semibold)
        openAppButton.layer.cornerRadius = 12
        openAppButton.isEnabled = false
        openAppButton.addTarget(self, action: #selector(handleOpenMainApp), for: .touchUpInside)
        openAppButton.translatesAutoresizingMaskIntoConstraints = false

        quickSendButton.setTitle("直接发送到电脑", for: .normal)
        quickSendButton.backgroundColor = UIColor(red: 42/255, green: 42/255, blue: 46/255, alpha: 1.0)
        quickSendButton.setTitleColor(UIColor(red: 236/255, green: 236/255, blue: 239/255, alpha: 1.0), for: .normal)
        quickSendButton.titleLabel?.font = .systemFont(ofSize: 14, weight: .medium)
        quickSendButton.layer.cornerRadius = 12
        quickSendButton.isEnabled = false
        quickSendButton.addTarget(self, action: #selector(handleQuickBackgroundUpload), for: .touchUpInside)
        quickSendButton.translatesAutoresizingMaskIntoConstraints = false

        cancelButton.setTitle("取消", for: .normal)
        cancelButton.setTitleColor(UIColor(red: 152/255, green: 152/255, blue: 160/255, alpha: 1.0), for: .normal)
        cancelButton.titleLabel?.font = .systemFont(ofSize: 14, weight: .regular)
        cancelButton.addTarget(self, action: #selector(handleCancel), for: .touchUpInside)
        cancelButton.translatesAutoresizingMaskIntoConstraints = false

        [titleLabel, statusLabel, openAppButton, quickSendButton, cancelButton].forEach { card.addSubview($0) }

        NSLayoutConstraint.activate([
            card.centerYAnchor.constraint(equalTo: view.centerYAnchor),
            card.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 20),
            card.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -20),

            titleLabel.topAnchor.constraint(equalTo: card.topAnchor, constant: 20),
            titleLabel.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 20),
            titleLabel.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -20),

            statusLabel.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 8),
            statusLabel.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 20),
            statusLabel.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -20),

            openAppButton.topAnchor.constraint(equalTo: statusLabel.bottomAnchor, constant: 18),
            openAppButton.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 20),
            openAppButton.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -20),
            openAppButton.heightAnchor.constraint(equalToConstant: 46),

            quickSendButton.topAnchor.constraint(equalTo: openAppButton.bottomAnchor, constant: 10),
            quickSendButton.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 20),
            quickSendButton.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -20),
            quickSendButton.heightAnchor.constraint(equalToConstant: 44),

            cancelButton.topAnchor.constraint(equalTo: quickSendButton.bottomAnchor, constant: 10),
            cancelButton.centerXAnchor.constraint(equalTo: card.centerXAnchor),
            cancelButton.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -16),
        ])
    }

    private func stageIncomingImages() {
        guard let containerURL = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: appGroupIdentifier) else {
            statusLabel.text = "暂时无法保存分享的图片，请打开 Alba 后从相册选图。"
            return
        }

        let id = "batch_\(Int(Date().timeIntervalSince1970))_\(UUID().uuidString.prefix(6))"
        batchId = id
        let batchDir = containerURL
            .appendingPathComponent("AlbaShareBatches", isDirectory: true)
            .appendingPathComponent(id, isDirectory: true)
        try? FileManager.default.createDirectory(at: batchDir, withIntermediateDirectories: true)

        let items = (extensionContext?.inputItems as? [NSExtensionItem]) ?? []
        var providers: [NSItemProvider] = []
        for item in items {
            for provider in item.attachments ?? [] {
                if provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) ||
                    provider.hasItemConformingToTypeIdentifier("public.image") {
                    providers.append(provider)
                }
            }
        }
        providers = Array(providers.prefix(maxImages))

        if providers.isEmpty {
            statusLabel.text = "未在本次分享中检测到图片文件。"
            return
        }

        let group = DispatchGroup()
        let lock = NSLock()
        var records: [[String: Any]] = []

        for (index, provider) in providers.enumerated() {
            group.enter()
            provider.loadItem(forTypeIdentifier: UTType.image.identifier, options: nil) { data, _ in
                defer { group.leave() }
                var imageData: Data?
                var filename = "alba_ios_\(Int(Date().timeIntervalSince1970))_\(index + 1).jpg"
                var mimeType = "image/jpeg"

                if let url = data as? URL {
                    imageData = try? Data(contentsOf: url)
                    filename = url.lastPathComponent
                    let ext = url.pathExtension.lowercased()
                    if ext == "png" { mimeType = "image/png" }
                    else if ext == "heic" || ext == "heif" { mimeType = "image/heic" }
                    else if ext == "webp" { mimeType = "image/webp" }
                } else if let image = data as? UIImage {
                    imageData = image.jpegData(compressionQuality: 0.92)
                } else if let raw = data as? Data {
                    imageData = raw
                }

                guard let bytes = imageData else { return }
                let destURL = batchDir.appendingPathComponent("\(index)_\(filename)")
                do {
                    try bytes.write(to: destURL, options: .atomic)
                    lock.lock()
                    records.append([
                        "uri": destURL.absoluteString,
                        "filename": filename,
                        "mimeType": mimeType,
                        "sourceApp": "iOS 分享面板",
                    ])
                    lock.unlock()
                } catch {
                    // Skip unreadable image attachment
                }
            }
        }

        group.notify(queue: .main) { [weak self] in
            guard let self else { return }
            self.stagedImages = records
            let manifest: [String: Any] = ["batchId": id, "images": records]
            if let manifestData = try? JSONSerialization.data(withJSONObject: manifest) {
                try? manifestData.write(to: batchDir.appendingPathComponent("batch.json"), options: .atomic)
                try? manifestData.write(to: containerURL.appendingPathComponent("pending_batch.json"), options: .atomic)
            }
            self.statusLabel.text = "已收下 \(records.count) 张图片，可以先写备注，也可以直接发送到电脑。"
            self.openAppButton.isEnabled = !records.isEmpty
            self.quickSendButton.isEnabled = !records.isEmpty
        }
    }

    @objc private func handleOpenMainApp() {
        guard let url = URL(string: "\(shareScheme)://share?batch=\(batchId)") else {
            completeExtension()
            return
        }
        var responder: UIResponder? = self
        while let current = responder {
            if let app = current as? UIApplication {
                app.open(url, options: [:], completionHandler: nil)
                break
            }
            responder = current.next
        }
        completeExtension()
    }

    @objc private func handleQuickBackgroundUpload() {
        guard let defaults = UserDefaults(suiteName: appGroupIdentifier),
              let serverUrl = defaults.string(forKey: "alba_server_url"),
              !serverUrl.isEmpty else {
            statusLabel.text = "还没连接电脑，正在打开 Alba，照片会先存进待同步列表…"
            handleOpenMainApp()
            return
        }
        let token = defaults.string(forKey: "alba_device_token") ?? ""
        let trimmedBase = serverUrl.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let endpoint = URL(string: "\(trimmedBase)/api/inspirations/ingest") else {
            handleOpenMainApp()
            return
        }

        quickSendButton.isEnabled = false
        statusLabel.text = "正在发送 \(stagedImages.count) 张图片到电脑…"

        let group = DispatchGroup()
        var succeeded = 0
        for item in stagedImages {
            guard let uriStr = item["uri"] as? String,
                  let fileURL = URL(string: uriStr),
                  let bytes = try? Data(contentsOf: fileURL) else { continue }
            group.enter()
            let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
            var req = URLRequest(url: endpoint)
            req.httpMethod = "POST"
            req.timeoutInterval = 15
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.setValue("application/json", forHTTPHeaderField: "Accept")
            req.setValue(digest, forHTTPHeaderField: "X-Idempotency-Key")
            if !token.isEmpty {
                req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            }
            let payload: [String: Any] = [
                "sha256": digest,
                "filename": item["filename"] as? String ?? "ios_share.jpg",
                "mimeType": item["mimeType"] as? String ?? "image/jpeg",
                "imageBase64": bytes.base64EncodedString(),
                "sceneBucket": defaults.string(forKey: "alba_default_scene") ?? "landscape",
                "polarity": "like",
                "note": "",
                "tags": [],
                "autoAnalyzeWithLlm": true,
                "sourceApp": "iOS Share Extension",
            ]
            req.httpBody = try? JSONSerialization.data(withJSONObject: payload)
            URLSession.shared.dataTask(with: req) { _, resp, _ in
                if let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) {
                    succeeded += 1
                }
                group.leave()
            }.resume()
        }

        group.notify(queue: .main) { [weak self] in
            guard let self else { return }
            if succeeded == self.stagedImages.count {
                self.statusLabel.text = "已发送 \(succeeded) 张参考图到电脑。"
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { self.completeExtension() }
            } else {
                self.statusLabel.text = "电脑暂时没有回应，照片都已保存好，打开 Alba 后会自动发送。"
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) { self.handleOpenMainApp() }
            }
        }
    }

    @objc private func handleCancel() {
        completeExtension()
    }

    private func completeExtension() {
        extensionContext?.completeRequest(returningItems: nil, completionHandler: nil)
    }
}
