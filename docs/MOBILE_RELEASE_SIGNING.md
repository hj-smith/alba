# Alba 移动端：内部测试包与正式发行签名

## 1. 仓库里的 Alba.apk 是内部测试包

`apps/alba-mobile-nsh/.nsh/out/Alba.apk` 由 `native/android/build.ps1` 不带参数构建，**使用 Android 调试密钥签名**：

| 项 | 值（2026-12-17 重建：界面文案改为大白话） |
|---|---|
| 证书 | `CN=Android Debug, O=Android, C=US` |
| 证书 SHA-256 | `a29f6bfed18e5584ccf0c2307f421228d33c4e294cb4c8347a783800b38f60a2` |
| 签名方案 | APK Signature Scheme v2 + v3 |
| 包名 / 版本 | `com.hjsmith.alba.nsh`，versionCode 1，0.1.0，minSdk 26，targetSdk 35 |
| APK SHA-256 | `3BC8B1E33396F8022593E67625F03F3D9160078722BFBBE7F1D5260AB627A508`（42,935,246 字节） |

调试密钥是每台开发机自动生成的公共格式证书，任何人都能用同样格式的证书签出包名相同的 APK，所以：

- 这个包**只用于本机或自家局域网内的测试安装**，不要上传网盘、群聊或应用商店，也不要发给外部用户；
- 用调试包装过的手机，以后改装正式包时签名不一致，系统会拒绝覆盖安装，需要先卸载（卸载会清掉手机上的待发照片和配对凭据，先把待发灵感送达电脑）。

## 2. Android 正式发行

### 2.1 生成发行 Keystore（只做一次，由持有者保管）

```powershell
$jdk = "$env:LOCALAPPDATA\Android\Sdk\jdk17\bin"
& "$jdk\keytool.exe" -genkeypair -v `
  -keystore D:\alba-signing\alba-release.jks `
  -alias alba -keyalg RSA -keysize 4096 -validity 10000 `
  -dname "CN=<发行者名称>, O=<组织>, C=CN"
```

- 口令按提示输入两次。Keystore 与口令**不进仓库、不进聊天记录**，离线备份两份。丢失后无法给已安装用户推送升级。
- 上架 Google Play 时建议开启 Play App Signing，上传密钥丢失可在 Play 控制台重置。

### 2.2 一键构建发行 APK / AAB

在 `apps/alba-mobile-nsh` 目录执行（PowerShell）：

```powershell
$env:NSH_KEYSTORE_PASSWORD = Read-Host '发行 Keystore 口令' -AsSecureString |
  ForEach-Object { [Runtime.InteropServices.Marshal]::PtrToStringBSTR([Runtime.InteropServices.Marshal]::SecureStringToBSTR($_)) }
powershell.exe -NoProfile -ExecutionPolicy Bypass -File native/android/build.ps1 `
  -Keystore D:\alba-signing\alba-release.jks -KeyAlias alba -Out .nsh/release
# 上架 Google Play 用 App Bundle：
powershell.exe -NoProfile -ExecutionPolicy Bypass -File native/android/build.ps1 `
  -Keystore D:\alba-signing\alba-release.jks -KeyAlias alba -Format aab -Out .nsh/release
Remove-Item Env:NSH_KEYSTORE_PASSWORD
```

脚本先编译相机 JAR，再调用 `nsh package --target android --keystore … --key-alias …`。也可用环境变量 `ALBA_KEYSTORE`、`ALBA_KEY_ALIAS` 代替参数。

发布前在 `nsh.json` 递增 `build`（versionCode，每次上架必须比上一版大）并按需修改 `version`。

### 2.3 验收

```powershell
$env:JAVA_HOME = "$env:LOCALAPPDATA\Android\Sdk\jdk17"
$bt = "$env:LOCALAPPDATA\Android\Sdk\build-tools\35.0.0"
& "$bt\apksigner.bat" verify --verbose --print-certs .nsh\release\Alba.apk
& "$bt\aapt2.exe" dump badging .nsh\release\Alba.apk | Select-String "package:|sdkVersion|targetSdkVersion"
Get-FileHash .nsh\release\Alba.apk -Algorithm SHA256
```

逐项核对：

1. `Verifies`，v2 与 v3 均为 `true`，`Number of signers: 1`；
2. 证书 DN 是发行证书，**不是** `CN=Android Debug`；证书 SHA-256 与持有者登记的指纹一致；
3. 包名 `com.hjsmith.alba.nsh`，versionCode 大于上一版；
4. 清单中相机入口 `com.hjsmith.alba.bridge.Capture` 为 `exported=false`：
   `& "$bt\aapt2.exe" dump xmltree .nsh\release\Alba.apk --file AndroidManifest.xml | Select-String -Context 0,1 "bridge.Capture"`；
5. 把 APK 的 SHA-256 与发布说明一起登记。

### 2.4 升级覆盖安装验证

在一台装有**上一版正式包**的测试手机上（保留待发灵感和配对）：

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" install -r .nsh\release\Alba.apk
```

- 应输出 `Success`；若是 `INSTALL_FAILED_UPDATE_INCOMPATIBLE`，说明签名证书与已装版本不同，停止发布并检查 Keystore；
- 打开应用：输入原解锁口令能解锁，未发送的灵感仍在，设备页显示原电脑；点「拍照」能打开系统相机并回到 Alba，从相册「分享」到 Alba 能收到图片。

本仓库 2026-12-16 用一次性测试 Keystore（`CN=Alba Signing Test`）完整跑过 2.2 与 2.3：构建退出码 0，`apksigner verify` 通过 v2/v3，单签名，证书 DN 为测试证书；测试 Keystore 与产物随后删除。升级覆盖安装需要真机或模拟器，尚未执行。

## 3. iPhone 真机签名

Alba 提供两套原生 iPhone 工程，可按你的开发环境选用：

### 3.1 纯 SwiftUI 原生 iPhone 版（`apps/alba-ios`，免 Mac / `xtool` 路线）

当前构建的 `Alba.ipa` 为**未签名内测包**（无 `LC_CODE_SIGNATURE` 与描述文件）：

| 项 | 值（v0.1.0，2026-12-18 终审签字） |
|---|---|
| 包标识 / 版本 | `com.hjsmith.alba.ios`，0.1.0（build 1），iOS 17.0+，ARM64 |
| IPA 字节数 | `1,919,721` 字节 |
| IPA SHA-256 | `43C0BC2B3046E1BDA82253E51AB75F0566850B82E92BD2826E8D026CA7A75932` |

免 Mac 安装到实体 iPhone（Linux / WSL + `xtool`）：

1. 运行 `xtool auth login`，使用本人 Apple ID 登录（免费账号签名的测试包有效期 7 天；付费 Apple Developer 账号可配置 App Store Connect API Key）。
2. 将 iPhone 通过数据线连接电脑并在手机端点击「信任」，于「设置 → 隐私与安全性」开启「开发者模式」（Windows 下通过 `usbipd-win` 透传 USB 给 WSL）。
3. 在 `apps/alba-ios` 目录运行 `xtool dev` 完成编译、签名与安装；首次打开前在「设置 → 通用 → VPN 与设备管理」信任开发者证书，并允许「本地网络」访问。
4. 仅离线构建未签名测试包时，可执行 `xtool dev build --configuration release --ipa`。

### 3.2 NSH 原生 iOS 版与相册分享扩展（`apps/alba-mobile-nsh`，macOS / Xcode 路线）

需要 macOS、Xcode、iOS 15+ SDK、Rust `aarch64-apple-ios` 目标、同版本 `nsh`（0.10.0），以及 Apple Developer 账号。

1. 在 Apple Developer 后台创建两个 App ID：`com.hjsmith.alba.nsh`（主应用）和 `com.hjsmith.alba.nsh.share`（分享扩展），都勾选 App Groups 并加入 `group.com.hjsmith.alba`。
2. 为两者各生成描述文件：开发测试用 Development（登记测试设备 UDID），对外分发用 Ad Hoc 或 App Store。下载为 `Alba.mobileprovision`、`AlbaShare.mobileprovision`。
3. 钥匙串里要有对应证书：`Apple Development: …`（测试）或 `Apple Distribution: …`（分发）。`security find-identity -v -p codesigning` 列出可用身份。
4. 在 `apps/alba-mobile-nsh` 目录执行：

   ```bash
   bash native/ios/package.sh --sign "Apple Distribution: <团队名> (<TEAMID>)" \
     --profile /path/to/Alba.mobileprovision \
     --profile /path/to/AlbaShare.mobileprovision
   ```

5. 验收：

   ```bash
   unzip -q -o native/ios/build/.nsh/out/Alba.ipa -d /tmp/alba-ipa   # 脚本在 native/ios/build 下打包
   codesign --verify --deep --strict --verbose=2 /tmp/alba-ipa/Payload/Alba.app
   codesign -d --entitlements :- /tmp/alba-ipa/Payload/Alba.app | grep -A2 application-groups
   codesign -d --entitlements :- /tmp/alba-ipa/Payload/Alba.app/PlugIns/AlbaShare.appex | grep -A2 application-groups
   ```

   两个目标都应带 `group.com.hjsmith.alba`，`codesign --verify` 无错误。
6. 真机安装后核对：相册分享到「存入 Alba」能收图、拍照可用、锁屏后重新打开仍需解锁口令、覆盖安装新版本后待发灵感保留。
7. App Store 分发：用 Xcode Organizer 或 `xcrun altool` / Transporter 上传 `.ipa`，每次递增 `build`。

## 4. 安全基线（两端都适用）

- 公网电脑地址一律只走 HTTPS（无放宽开关）；只有本机、10.x、172.16–31.x、192.168.x、Tailscale 100.64–127.x、IPv6 ULA/链路本地、单段主机名及 `.local` / `.lan` / `.home.arpa` 等局域网地址允许 `http://`。
- NSH 客户端的网络请求由 NSH 运行时的 Rust 网络栈发出，不经过 Android 的 `network_security_config`；明文范围由应用内地址校验统一把关（每个请求发出前都检查）。Android 的网络安全配置只能按域名列白名单，无法表达 `192.168.0.0/16` 这类网段，NSH 0.10.0 打包配置也不提供自定义 `res/xml` 与 `<application android:networkSecurityConfig>` 的入口，因此清单中 `usesCleartextTraffic` 维持开启，以保证局域网 HTTP 可用。
- 相机入口 `Capture` 不导出、无 intent-filter，外部应用无法唤起；应用内通过 NSH 宿主的 `OpenUrlHandler` 以显式 Intent 打开（`native/android/CameraRoute.java`）。
