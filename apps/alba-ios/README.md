# Alba 晨曦 · iPhone 原生版

纯 SwiftUI 写的 iPhone 伴侣应用，和电脑上的 Alba 配对后：

- **灵感**：从相册选图（一次最多 16 张）或拍照，写备注、标签，标“喜欢 / 避雷”，存进灵感库。没网也能先收下，联网后自动发给电脑。电脑分析出来的色板、风格摘要、调色参数方案会显示在卡片上，可以一键“在电脑上套用这套调色”。
- **审片**：在沙发上看电脑最近导出的成片（网格 / 列表），全屏看图，1–5 星、留用 / 淘汰直接存回电脑；给单张照片让电脑重新生成高清照片；发起智能批量精修（4 种风格 × 3 档变化程度），看任务进度。
- **设备**：填电脑地址 + 6 位配对码配对、测试连接、解除配对；夜间暗房 / 日间中性灰切换。

和电脑说话的协议、地址规则、提示文案逐条对齐 `apps/alba-mobile-nsh/src/protocol.ts` 与 `crates/alba-sync`。

## 工程结构

```text
apps/alba-ios/
├── Package.swift          SwiftPM 6.0，iOS 17 起
├── xtool.yml              bundleID com.hjsmith.alba.ios
├── Resources/             Info.plist、AppIcon.png（1024×1024，按 alba.svg 渲染）
├── Sources/AlbaCore/      只用 Foundation，iPhone 和 Linux 都能编译、测试
│   ├── HostPolicy.swift   电脑地址规则：局域网可明文，公网只走 HTTPS，没有开关能放宽
│   ├── Models.swift       灵感、调色方案（三种写法都认）、成片、修图任务回执、文案
│   ├── SyncClient.swift   全部同步接口；拒绝跳转；401/403/409 等换成人话；纯 Swift SHA-256
│   └── OutboxStore.swift  离线待发队列：原子写入、按 SHA-256 去重、只留最新一版备注、失败次数、重新配对后恢复
├── Sources/Alba/          SwiftUI 界面（只在 iOS 上编译）
│   ├── AlbaApp.swift      入口
│   ├── AppStore.swift     全部状态与动作：同步循环、离线入队、审片冲突处理
│   ├── KeychainVault.swift 配对凭证放 iOS 钥匙串（仅本机、首次解锁后可读）
│   ├── Theme.swift        暗房配色与通用组件
│   ├── RootView.swift     顶部状态、提示条、三栏导航
│   ├── InspirationView.swift / StudioView.swift / SettingsView.swift
└── Tests/AlbaCoreTests/   单元测试 + 本地模拟电脑端 + 真 alba.exe 联调
```

## 免 Mac 编译（Linux / WSL + xtool）

使用 Swift 6 工具链与 `xtool`（无需 macOS 与 Apple 账号即可编译未签名测试 IPA）：

```bash
. ~/.local/share/swiftly/env.sh
mkdir -p /tmp/alba_ios_build && cd /tmp/alba_ios_build
cp -r /path/to/alba/apps/alba-ios/{Sources,Tests,Resources,Package.swift,xtool.yml} .

swift test                                                   # Linux 上跑全部单元测试
(sleep 5; echo) | xtool dev build --configuration release --ipa   # 出未签名的 xtool/Alba.ipa
cp xtool/Alba.ipa /path/to/alba/apps/alba-ios/build/
```

`(sleep 5; echo) |` 不能省：在非交互脚本里运行 `xtool` 时若 stdin 指向空设备可能异常退出。

### 和真电脑端联调

`Tests/AlbaCoreTests` 里的 `LiveSyncServerTests` 平时自动跳过；设置以下环境变量即可针对真实的 `alba sync-server` 跑完整同步流程（配对 → 连通检测 → 上传与去重 → 灵感库 → 改备注 → 成片 → 打星留用 → 批量精修 / 重新生成高清照片 → 任务列表 → 只读设备被拒 → 失效凭证）：

```bash
ALBA_LIVE_BASE=http://127.0.0.1:18787 ALBA_LIVE_CODE=123456 ALBA_LIVE_PHOTO=<一张成片的 id> ALBA_LIVE_PHOTO2=<另一张 5 星留用、修订号 1 的成片 id> swift test
swift test -c release -Xswiftc -enable-testing        # 优化编译下再跑一遍（数值格式化等不能因优化而闪退）
```

电脑端用 `alba sync-server --bind 127.0.0.1:0 --pair --data <临时目录>` 启动，第一行打印配对码。`R17LiveTests` 还会用两台完整权限设备验证并发审片（旧修订号得到 409 并带回最新状态，按最新状态只提交淘汰后合并为 2★ 淘汰 rev 3），以及受限设备重复上传同图不覆盖已有备注；预置成片可直接写进临时目录的 `sync.json` 与 `gallery_thumbs/<id>.jpg`。

## 装到测试虚拟 iPhone（如 vphone）

```powershell
# 启动虚拟 iPhone 后安装并启动未签名内测包：
python -I "<vphone-dir>\vphoned.py" install .\apps\alba-ios\build\Alba.ipa --launch com.hjsmith.alba.ios
```

## 装到真 iPhone（免 Mac，需要本人登录一次）

1. 在装有 `xtool` 的 Linux / WSL 环境运行 `xtool auth login`，用 Apple ID + 密码 + 双重验证码登录（免费账号签的包 7 天有效，付费开发者账号可用 API Key）。密码和验证码只能本人输入。
2. 装 usbipd-win（需要管理员权限），把用数据线连上的 iPhone 转给 WSL；iPhone 上点“信任这台电脑”，并在“设置 → 隐私与安全性”里打开开发者模式。
3. 在工程目录运行 `xtool dev`：编译、签名并装到手机。
4. 第一次打开时在“设置 → 通用 → VPN 与设备管理”里信任你的开发者证书；连电脑时允许“本地网络”访问。

签名后钥匙串、相机、相册权限都会按正式 App 工作。

## 还没做的

- 系统分享菜单里的“存入 Alba”（需要再加一个分享扩展）。现在请在应用里从相册选图。
- 真 iPhone 上的签名安装没有实测（需要登录 Apple ID）。
