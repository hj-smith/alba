# Alba 晨曦 · Native Shell 手机端

> **安装包签名说明**：仓库构建出的 `.nsh/out/Alba.apk` 使用 Android 调试密钥（`CN=Android Debug`）签名，**仅供本机 / 局域网内部测试安装**，不要对外分发。公开发布必须由持有者用正式发行 Keystore 签名，并通过 `apksigner verify` 与升级覆盖安装验证，步骤见 [移动端发行签名手册](../../docs/MOBILE_RELEASE_SIGNING.md)。

用 NSH 0.10.0 的 TSX、原生视图与系统标签栏实现。这个目录独立构建，不要求改动 Alba 的 Cargo 工作区或 Expo 客户端。入口为 [App.tsx](App.tsx)，各平台的打包说明见 [原生接入](native/README.md)。

## 开始使用

1. 在电脑的 Alba 设备配对页启用同步。让手机与电脑处于同一可信局域网，或通过 Tailscale 互通。
2. 打开设备页，填写电脑地址、6 位一次性配对码和至少 8 位本机解锁口令。口令只在手机使用。地址不写协议时，本机与局域网地址（10.x、172.16–31.x、192.168.x、Tailscale 100.64–127.x、`.local`）按 `http://` 连接，其余地址（含 `example.com:8787` 这类带端口的公网主机）一律按 `https://` 连接；公网主机写 `http://` 会被拒绝，除非在设备页开启「允许局域网明文 HTTP」（只在自定义域名确实指向局域网时开启）。
3. 在灵感库选图、拍照或接收分享。逐张填写备注和标签，选择喜欢或避雷后保存。未配对也可以保存，配对后点“发送给当前电脑”。重新启动应用时先解锁，应用在前台自动重试未成功的同步。
4. 电脑返回 OKLab 五色和审美摘要后，向下查看配方。电脑没有接入大模型分析时（例如 NAS 单独运行同步服务），上传回执带 `llm_analysis_deferred: true`，卡片显示「已送达电脑，等待大模型分析」，不会当作分析完成。配方可用时点“推送到电脑套用”。电脑没有生成配方时，手机不会自行补数。桌面如果只有规则摘要，手机按原文显示。
5. 审片页显示最近导出的成片。点开预览即可打星、切换留用或淘汰、输入重算要求，点照片会放大全屏。预览分辨率取决于电脑提供的缩略图。批量修图使用电脑当前批次。任务执行依赖电脑端启用对应的处理器。
6. 解除配对清除本机加密凭据，保留未同步照片。需要彻底撤销旧令牌时，请在电脑上撤销授权。重新配对同名同址电脑后，在设备页核对并手动恢复原配对的待传记录。

## 构建和验证

用官方 [NSH CLI](https://nsh.dev/docs/cli.md) 0.10.0。Windows 使用 PowerShell，在本目录执行。首次安装后重新打开终端，或把用户目录下的 NSH bin 加入当前终端的 PATH。

```powershell
$env:NSH_VERSION = 'v0.10.0'
Invoke-RestMethod https://nsh.dev/install.ps1 | Invoke-Expression
nsh --version
nsh check
nsh test
python -X utf8 -B verify_sync.py          # 静态契约 + 用 target/release/alba.exe 实机往返；--no-live 只做静态
nsh build
nsh package --target web -o .nsh/out/web
nsh package --target windows -o .nsh/out/windows
powershell.exe -NoProfile -ExecutionPolicy Bypass -File native/android/build.ps1
```

- Android 打包脚本先编译相机 JAR（含显式相机路由 `CameraRoute`），再执行 `nsh package --target android`。输出为 `.nsh/out/Alba.apk`，不带参数时使用调试密钥（`CN=Android Debug`，仅限内部测试）；传 `-Keystore … -KeyAlias …` 并设置 `NSH_KEYSTORE_PASSWORD` 即用发行密钥签名，`-Format aab` 输出 App Bundle。支持 arm64-v8a 和 armeabi-v7a。打包后可用 Android SDK 的 apksigner verify 检查。
- Windows 直接预览用 `nsh run --target windows`。Web 发布目录为 `.nsh/out/web/Alba`，需通过 HTTPS 或 localhost 提供，连接电脑还需服务器允许网页来源。NSH 0.10.0 的 `build` 不接受 `--target`，Web 打包使用 `package`。
- iPhone 需要 Mac、Xcode、Rust 和两个匹配 App Group 的描述文件。执行 `bash native/ios/package.sh` 以加入相机和分享扩展。直接打包顶层工程不会加入 iOS 扩展。
- `nsh check` 在 Windows 上会提示两条 Android 专用路径对 Windows 无效。它们仅授权读取该包的系统分享缓存。默认主用户路径为 `/data/user/0` 或 `/data/data`。多用户或工作资料的缓存目录可能不同。
- `nsh test` 包含无头原生界面、网络请求回放和纯函数测试，使用受控响应，不需要访问真实相册或配对真实电脑。`verify_sync.py` 先读本仓库的 alba-sync 源码核对路由与结构（必需字段缺失即失败；服务端新增的可选字段若客户端已消费则检查客户端有对应处理，其余只列出），再在临时目录、空闲回环端口启动 `alba.exe sync-server --pair`，真跑配对、Ping、上传回执（未接分析钩子时 `llm_analysis_deferred=true`）、去重、列表、PATCH、成片、批修指令与错误令牌拒绝，结束时结束进程、删除临时目录并确认端口释放。两者均不能替代两台设备联网实测。

## 同步与数据存储

| 操作 | 与本地 alba-sync 对应的接口 |
| --- | --- |
| 服务身份、配对、认证 | GET /api/health、POST /api/device-pair/exchange、GET /api/device-pair/ping |
| 灵感 | GET /api/inspirations、GET /api/inspirations/{id}/thumb、POST /api/inspirations/ingest、PATCH /api/inspirations/{id} |
| 审片 | GET /api/gallery/recent、GET /api/gallery/{id}/thumb、POST /api/studio/review |
| 暗房 | POST /api/studio/command、GET /api/studio/commands |

配对交换使用 `code/deviceName/platform`。所有私有请求使用 Bearer，禁止跟随重定向。缩略图从已配对地址拼接路径，使用 Blob URL 展示，列表回收时释放。原生视图负责列表虚拟化和导航。上传契约要求 JSON 的 `image` 字段携带 Base64，编码需要复制数据。

- 加密范围：配对令牌由本机解锁口令经 PBKDF2-SHA256（600,000 轮、随机盐）派生 AES-256-GCM 密钥加密，加密时绑定服务器地址、名称、设备 ID 和协议版本，口令和明文令牌不写入 Storage。待发图片缓存、备注和标签保存在应用私有目录，不另行加密，靠系统沙箱隔离；送达电脑后自动删除。
- 同一张图被草稿、编辑中的照片和多条待发记录按 SHA-256 共享一份本地副本。落盘与释放走同一条串行链：释放前先等草稿与发件箱写完，再确认没有任何草稿、编辑中照片或未发记录引用该哈希，避免同图再次接收与旧任务清理交错时误删。
- 原生图片按 SHA-256 命名，每块 4 MiB，读回校验后上传。没有数据目录的嵌入宿主使用 Storage，受其 5 MB 配额约束。相册选图最长边限制为 2560，直接分享或拍摄的图片受服务端单张 32 MiB 限制。无法解码的 HEIC 请导出 JPEG 后重选。
- 服务端协议 0.1 没有永久主机编号。本机以规范化地址、电脑名、配对设备 ID 生成 server_id，队列使用 `(server_id, content_sha, meta_version)` 标识每次修改。相同内容和元数据去重，新修改取代旧待传版本。仅精确匹配当前版本的回执能标记完成。已存入桌面库的灵感改备注走 PATCH。未指派记录不会自动发送。
- 前台每 5 秒同步命令状态和待传队列，每 4 次轮询刷新图库。批修返回 `partial_failed` 时显示「部分失败 · 成功 N / 失败 M / 共 K」，不显示成全部完成；成片带 `revision` 时，修订号更旧的列表快照不覆盖本机已确认的评分。审片先在手机显示，失败时恢复原值。重算、套用与批修用 `command` 字段提交，不自动重发。切到后台时停止定时器。失败回执显示电脑返回的原因。

## 官方参考

[工程配置](https://nsh.dev/docs/project-structure.md) · [平台差异](https://nsh.dev/docs/platform-specific.md) · [移动组件](https://nsh.dev/modules/nsh-mobile.md) · [原生组件与 Storage](https://nsh.dev/modules/nsh.md) · [标准模块](https://nsh.dev/modules/standard-modules.md) · [网络与全局 API](https://nsh.dev/modules/globals.md) · [打包](https://nsh.dev/docs/packaging.md)
