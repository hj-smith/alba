import UIKit
import UniformTypeIdentifiers
import ImageIO

@objc(ShareController)
final class ShareController: UIViewController {
    private let status = UILabel()
    private let done = UIButton(type: .system)
    private var started = false

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .systemBackground
        status.numberOfLines = 0
        status.textAlignment = .center
        status.text = "正在收取照片…"
        done.setTitle("完成", for: .normal)
        done.isHidden = true
        done.addTarget(self, action: #selector(finish), for: .touchUpInside)
        let stack = UIStackView(arrangedSubviews: [status, done])
        stack.axis = .vertical
        stack.spacing = 20
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 24),
            stack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -24),
            stack.centerYAnchor.constraint(equalTo: view.centerYAnchor)
        ])
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        guard !started else { return }
        started = true
        let items = extensionContext?.inputItems as? [NSExtensionItem] ?? []
        let images = items.flatMap { $0.attachments ?? [] }.filter {
            $0.hasItemConformingToTypeIdentifier(UTType.image.identifier)
        }
        guard let root = FileManager.default.containerURL(
            forSecurityApplicationGroupIdentifier: "group.com.hjsmith.alba"
        ) else { show("暂时无法保存分享的照片，请打开 Alba 后从相册选图。"); return }
        let dir = root.appendingPathComponent("Alba", isDirectory: true)
        Task {
            var saved = 0
            var errors: [String] = []
            for image in images {
                do {
                    try await save(image, in: dir)
                    saved += 1
                } catch { errors.append(error.localizedDescription) }
            }
            if saved == 0 && errors.isEmpty { show("没有收到图片，请从相册分享。"); return }
            let detail = errors.isEmpty ? "" : "\n未保存 \(errors.count) 张 · \(errors.first!)"
            show("已保存 \(saved) 张。打开 Alba 整理备注。"+detail)
            if saved > 0 && errors.isEmpty {
                // The system may decline to open the containing app from a Share Extension.
                extensionContext?.open(URL(string:"alba://share")!) { _ in }
            }
        }
    }

    private func save(_ image: NSItemProvider, in dir: URL) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            image.loadFileRepresentation(forTypeIdentifier: UTType.image.identifier) { file, error in
                do {
                    if let error = error { throw error }
                    try autoreleasepool {
                        let options: [CFString: Any] = [
                            kCGImageSourceCreateThumbnailFromImageAlways: true,
                            kCGImageSourceCreateThumbnailWithTransform: true,
                            kCGImageSourceThumbnailMaxPixelSize: 2560
                        ]
                        guard let file = file,
                              let source = CGImageSourceCreateWithURL(file as CFURL, nil),
                              let cg = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary),
                              let data = UIImage(cgImage: cg).jpegData(compressionQuality: 0.92)
                        else { throw CocoaError(.fileReadCorruptFile) }
                        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                        let name = UUID().uuidString.lowercased() + ".jpg"
                        try data.write(to: dir.appendingPathComponent(name), options: [.atomic, .completeFileProtection])
                    }
                    continuation.resume()
                } catch { continuation.resume(throwing: error) }
            }
        }
    }

    private func show(_ message: String) {
        status.text = message
        done.isHidden = false
    }

    @objc private func finish() {
        extensionContext?.completeRequest(returningItems: nil)
    }
}
