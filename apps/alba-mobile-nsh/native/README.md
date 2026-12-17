# 相机和系统分享接入

> **签名**：`build.ps1` 不带参数时产出的 `.nsh/out/Alba.apk` 使用 Android 调试密钥（`CN=Android Debug`），**仅供本机 / 局域网内部测试安装**。公开发布由持有者用正式发行 Keystore 签名（`build.ps1 -Keystore … -KeyAlias …`），再做 `apksigner verify` 与升级覆盖安装验证，见 [移动端发行签名手册](../../../docs/MOBILE_RELEASE_SIGNING.md)；iPhone 真机签名步骤也在其中。

本工程使用官方预编译宿主与 NSH 0.10.0 打包配置。[Android](https://nsh.dev/docs/android.md) 和 [iOS](https://nsh.dev/docs/ios.md) 的嵌入式宿主模式也可复用相同的 TSX 处理逻辑。

## Android

在工程目录执行 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File native/android/build.ps1`。需要 JDK 17、Android SDK 35、build-tools、platform-tools 和 NSH。已有 JAVA_HOME、ANDROID_HOME 时沿用，否则使用本机 Android SDK 路径及其 jdk17 子目录。

1. [nsh.json](../nsh.json) 声明 fileTypes 的 image/*。官方 AppActivity 生成 SEND 与 SEND_MULTIPLE，ShareReceiver 读取 content URI 并复制到私有分享缓存。启动和运行中都通过 [share.ts](android/share.ts) 的 Application.on("openFiles") 接收。应用按文件读取并复制到 SHA-256 草稿，用户确认后才上传。勿再添加第二个分享 Activity，以免系统显示重复入口。参考 [NSH 打开文件](https://nsh.dev/modules/nsh-desktop.md#opening-files)。
2. [Capture.java](android/Capture.java) 打开系统相机，清单中为 `exported=false` 且没有 intent-filter，外部应用无法唤起。Android 14 起应用自己发出的隐式 Intent 也不再投递给非导出组件，而 NSH 宿主的 openUrl 是隐式 VIEW Intent；因此 [CameraRoute.java](android/CameraRoute.java) 由 PhotoOutput 在进程启动时注册生命周期回调，在宿主界面恢复时通过 NSH 公开接口 `NshView.setOpenUrlHandler` 接管：`alba-camera://capture` 改为指向 Capture 的显式 Intent，其余链接照旧用 VIEW Intent 打开。`android/stubs/` 下的 NshView 只是编译期桩，不打进 JAR。[PhotoOutput.java](android/PhotoOutput.java) 是不导出、按临时 URI 授权的图片输出提供者。拍摄成功后将照片移到应用的 incoming，再显式回到本包的 alba://share。分享回调和恢复前台都会收取 incoming。链接不接受外部文件路径。
3. 脚本编译相机 JAR，nsh.json 的 android.libraries、android.application 和 android.queries 把它接入安装包。若更新包名，同时修改 manifest 中 provider 的 authorities 和分享缓存读取目录。签名发布需自行提供发行密钥。默认调试密钥仅供内部安装验证。
   明文流量：NSH 的网络请求走其 Rust 网络栈，不受 Android `network_security_config` 约束；网络安全配置也只能按域名列白名单，无法表达私网网段，且 NSH 0.10.0 打包配置没有自定义 `res/xml` 和 `<application android:networkSecurityConfig>` 的入口。所以明文范围由应用内地址校验把关（`src/protocol.ts` 的 `normalize` 与每次请求前的检查），清单保留 `usesCleartextTraffic=true` 以保证局域网 HTTP 可用。
4. 从系统相册分别分享一张和多张照片，检查冷启动、热启动、取消拍照、断网存入、恢复网络重试，以及照片授权拒绝时的提示。小红书或 Instagram 只分享链接时，先保存有使用权的照片到相册。

## iPhone

在有 Xcode、iOS 15+ SDK、Rust aarch64-apple-ios 目标和同版 nsh 的 Mac 上执行下列命令。先让两个 App ID 均具备 group.com.hjsmith.alba 的 App Group 权限，再生成描述文件。

```bash
bash native/ios/package.sh --sign "Apple Development: …" \
  --profile /path/to/Alba.mobileprovision \
  --profile /path/to/AlbaShare.mobileprovision
```

- 主应用使用 com.hjsmith.alba.nsh，扩展使用 com.hjsmith.alba.nsh.share。脚本在 native/ios/build 下准备独立打包目录，不覆写顶层工程。它编译 [ShareController.swift](ios/ShareController.swift) 和 [Info.plist](ios/Info.plist) 为 AlbaShare.appex，写入 ios.extensions，并为两个目标声明相同的 App Group。[官方打包规范](https://nsh.dev/docs/packaging.md#app-extensions)说明了扩展签名方式。
- 扩展逐张读取系统临时 URL，使用 ImageIO 按方向缩放并原子写入共享目录。最多 16 张。完成后尝试 alba://share。iOS 可能不允许分享扩展唤起宿主，点“完成”后手动打开 Alba 也可收取，不依赖唤起成功。
- [移动端入口](ios/mobile.ts.in) 在打包目录取代通用 mobile.ts。拍照使用 [官方 nsh-extra Camera](https://nsh.dev/docs/nshm.md#camera)。[本地 nshm](ios/bridge/src/lib.rs) 调用 [Inbox.m](ios/bridge/Inbox.m) 获取系统授予的共享目录，复制完成后才移除共享副本。主应用持久化草稿后才清除 incoming。令牌不进入共享容器。
- Windows 只能检查此桥的通用 Rust 部分和 plist 结构。设备签名、系统分享菜单、相机权限、后台返回和实图显示需要在 Mac 与 iPhone 上验证。
